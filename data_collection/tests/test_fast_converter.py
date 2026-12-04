import copy
import json
import pathlib
import unittest
import zipfile

from data_collection.scripts.common.paths import DATASET_CONTRACT_PATH
from data_collection.scripts.processing import convert_wave_smoke as wave_converter
from data_collection.tests import test_wave_converter as pilot_tests
from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[1]


class FastConverterTests(unittest.TestCase):
    def setUp(self):
        self.fixture = pilot_tests.WaveConverterTests()
        self.fixture.setUp()
        self.root = self.fixture.root
        self.source_directory = self.fixture.source_directory
        self.registry_path = self.fixture.registry_path

    def tearDown(self):
        self.fixture.tearDown()

    def prepare(self, cycles):
        arrays = copy.deepcopy(self.fixture.arrays["000-continue"])
        meta = copy.deepcopy(self.fixture.metadatas["000-continue"])
        for k in [
            "left_wrist_xyz_torso_m",
            "elbows_xyz_torso_m",
            "hand_up_projections",
            "hand_forward_projections",
        ]:
            del arrays[k]
        self.fixture.arrays = {}
        self.fixture.metadatas = {}
        for group in range(10):
            for branch in ["c", "s", "r"]:
                eid = f"{group:02d}-{branch}"
                d = copy.deepcopy(meta)
                gid = f"fork-{group:02d}"
                d.update(
                    episode_id=eid,
                    group_id=gid,
                    split="val" if group == 9 else "train",
                    visitor_scene={
                        "branch_group": gid,
                        "group_index": group,
                        "group_seed": 123000 + group,
                    },
                    source={"wave_hz": cycles / 13.8},
                )
                self.fixture.arrays[eid] = copy.deepcopy(arrays)
                self.fixture.metadatas[eid] = d
        self.fixture.save_source()

    def runconvert(self, cycles):
        return wave_converter.convert(
            self.source_directory,
            self.root / f"fast{cycles}",
            self.registry_path,
            f"wave_fast{cycles}_v1",
        )

    def test_fast12_full_fixture(self):
        self.check_full(12)

    def test_fast16_full_fixture(self):
        self.check_full(16)

    def check_full(self, cycles):
        self.prepare(cycles)
        before = {
            str(file_path): validator.sha256_file(file_path)
            for file_path in self.source_directory.rglob("*")
            if file_path.is_file()
        }
        report = self.runconvert(cycles)
        dst = self.root / f"fast{cycles}"
        self.assertEqual(report["validation"]["status"], "passed")
        self.assertEqual(len(report["episodes"]), 30)
        self.assertEqual(
            before,
            {
                str(file_path): validator.sha256_file(file_path)
                for file_path in self.source_directory.rglob("*")
                if file_path.is_file()
            },
        )
        collection_metadata = validator.read_json(dst / "collection.json")
        self.assertEqual(collection_metadata["collection_id"], f"wave_fast{cycles}_v1")
        self.assertEqual(
            collection_metadata["grouping_policy"]["id"], "wave_fast_shared_visitors"
        )
        for row in report["episodes"]:
            eid = row["episode_id"]
            arrays = validator.load_npz(dst / "episodes" / (eid + ".npz"))
            episode_metadata = validator.read_json(dst / "episodes" / (eid + ".json"))
            self.assertNotIn("wrist_position_m", arrays)
            self.assertNotIn("elbow_position_m", arrays)
            self.assertNotIn("reference_joint_pos_rad", arrays)
            self.assertEqual(episode_metadata["collection_id"], f"wave_fast{cycles}_v1")
            self.assertEqual(
                episode_metadata["group_id"], self.fixture.metadatas[eid]["group_id"]
            )
            self.assertEqual(
                set(row["array_disposition"]), set(self.fixture.arrays[eid])
            )
            self.assertEqual(
                episode_metadata["provenance"]["parameters"]["source_collection_id"],
                f"wave_fast{cycles}_v1",
            )
            with (
                zipfile.ZipFile(
                    self.source_directory / "episodes" / (eid + ".npz")
                ) as original,
                zipfile.ZipFile(dst / "episodes" / (eid + ".annotations.npz")) as extra,
            ):
                self.assertIn("right_wrist_xyz_torso_m.npy", extra.namelist())
                for name in extra.namelist():
                    self.assertEqual(original.read(name), extra.read(name))
                for missing in [
                    "left_wrist_xyz_torso_m.npy",
                    "hand_up_projections.npy",
                    "hand_forward_projections.npy",
                ]:
                    self.assertNotIn(missing, extra.namelist())
        self.assertEqual(
            validator.validate(dst, DATASET_CONTRACT_PATH, self.registry_path, True)[
                "status"
            ],
            "passed",
        )

    def test_frequency_mismatch_rejected(self):
        self.prepare(12)
        with self.assertRaises(ValueError):
            self.runconvert(16)
        self.assertFalse((self.root / "fast16").exists())

    def test_unknown_field_rejected(self):
        self.prepare(12)
        self.fixture.arrays["00-c"]["unexpected"] = ("<f8", (3,), [0] * 3)
        self.fixture.save_source()
        with self.assertRaises(ValueError):
            self.runconvert(12)

    def test_unregistered_collection_rejected(self):
        with self.assertRaises(ValueError):
            wave_converter.convert(
                self.source_directory, self.root / "bad", self.registry_path, "other"
            )

    def test_duplicate_ids_rejected(self):
        self.prepare(12)
        rows = self.fixture.rows
        rows[1]["episode_id"] = rows[0]["episode_id"]
        (self.source_directory / "manifest.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in rows)
        )
        with self.assertRaises(ValueError):
            self.runconvert(12)

    def test_missing_episode_rejected(self):
        self.prepare(12)
        (self.source_directory / "manifest.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in self.fixture.rows[:-1])
        )
        with self.assertRaises(ValueError):
            self.runconvert(12)

    def test_group_split_conflict_rejected(self):
        self.prepare(12)
        self.fixture.metadatas["00-s"]["split"] = "val"
        self.fixture.save_source()
        with self.assertRaises(ValueError):
            self.runconvert(12)

    def test_group_seed_missing_rejected(self):
        self.prepare(12)
        del self.fixture.metadatas["00-c"]["visitor_scene"]["group_seed"]
        self.fixture.save_source()
        with self.assertRaises(ValueError):
            self.runconvert(12)

    def test_inconsistent_group_seed_rejected(self):
        self.prepare(12)
        self.fixture.metadatas["00-s"]["visitor_scene"]["group_seed"] = 999
        self.fixture.save_source()
        with self.assertRaises(ValueError):
            self.runconvert(12)

    def test_smoke_profile_still_accepted(self):
        # Historical smoke profile remains byte-identical and supported, not overwritten by fast schema.
        profile = validator.read_json(wave_converter.PROFILE)
        self.assertNotIn("right_wrist_xyz_torso_m", profile["arrays"])
        self.assertIn("hand_up_projections", profile["arrays"])
        self.assertNotEqual(
            validator.sha256_file(wave_converter.PROFILE),
            validator.sha256_file(wave_converter.FAST_PROFILE),
        )
        self.assertEqual(self.fixture.runconvert()["validation"]["status"], "passed")


if __name__ == "__main__":
    unittest.main()
