import json
import pathlib
import tempfile
import unittest
import zipfile

from data_collection.scripts.common.paths import DATASET_CONTRACT_PATH
from data_collection.scripts.common.robot import G1_JOINT_NAMES
from data_collection.scripts.common.serialization import write_json
from data_collection.scripts.processing import convert_wave_smoke as wave_converter
from data_collection.tests.test_contract import make_npy_bytes
from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[1]


class WaveConverterTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="wave test ")
        self.root = pathlib.Path(self.temporary_directory.name)
        self.source_directory = self.root / "source"
        (self.source_directory / "episodes").mkdir(parents=True)
        self.destination_directory = self.root / "converted"
        self.registry_path = self.root / "skills.json"
        write_json(
            self.registry_path,
            {
                "registry_id": "humanoid_motion_skills",
                "registry_version": "1.0.0",
                "skills": [
                    {
                        "skill_id": "wave_greet",
                        "action_name": "Wave to Greet the Visitor",
                    }
                ],
            },
        )
        self.rows = []
        self.arrays = {}
        self.metadatas = {}
        profile = validator.read_json(wave_converter.PROFILE)
        for eid in ["000-continue", "000-reverse"]:
            n = 3
            arrays = {
                k: (
                    "<f8" if s["dtype"] == "float64" else "|b1",
                    tuple(n if x == "T" else x for x in s["shape"]),
                    [0.0]
                    * (
                        wave_converter.math.prod(
                            n if x == "T" else x for x in s["shape"]
                        )
                    ),
                )
                for k, s in profile["arrays"].items()
                if not s.get("optional")
            }
            arrays.update(
                {
                    "time_s": ("<f8", (n,), [0.005, 0.025, 0.045]),
                    "joint_names": ("<U26", (29,), G1_JOINT_NAMES),
                    "joint_pos_rad": ("<f8", (n, 29), [0.1] * (n * 29)),
                    "joint_vel_rad_s": ("<f8", (n, 29), [0.2] * (n * 29)),
                    "root_pose_wxyz_m": ("<f8", (n, 7), [1, 2, 3, 1, 0, 0, 0] * n),
                    "root_velocity": ("<f8", (n, 6), [1, 2, 3, 4, 5, 6] * n),
                    "left_wrist_xyz_torso_m": ("<f8", (n, 3), [1, 2, 3] * n),
                    "right_wrist_xyz_torso_m": ("<f8", (n, 3), [4, 5, 6] * n),
                    "elbows_xyz_torso_m": ("<f8", (n, 2, 3), [0] * (n * 6)),
                    "foot_contact": ("|b1", (n, 2), [True, False] * n),
                    "visitor_xy_world_m": ("<f8", (n, 2), [0] * 6),
                    "visitor_velocity_world_m_s": ("<f8", (n, 2), [0] * 6),
                    "visitor_yaw_world_rad": ("<f8", (n,), [0] * 3),
                    "nominal_fps": ("<f8", (), [50]),
                    "intent_id": ("<U33", (), ["attract_attention_wave_right_hand"]),
                }
            )
            arrays["torso_quat_wxyz"] = ("<f8", (n, 4), [1, 0, 0, 0] * n)
            meta = {
                "episode_id": eid,
                "group_id": "visitor-0",
                "capture_profile": "crossing-reference",
                "trajectory_kind": "executed_mujoco",
                "intent": "attract_attention_wave_right_hand",
                "intention": "attract_attention",
                "quality": {"passing": True, "metric": 0.123},
                "provenance": {
                    "intent": "attract_attention",
                    "case": {"split": "train"},
                    "simulation_trial": "/historical/runtime/trial",
                },
            }
            self.arrays[eid] = arrays
            self.metadatas[eid] = meta
        self.save_source()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def save_source(self):
        self.rows = []
        for eid, arrays in self.arrays.items():
            file_path = self.source_directory / "episodes" / (eid + ".npz")
            with zipfile.ZipFile(file_path, "w") as z:
                for k, args in arrays.items():
                    z.writestr(k + ".npy", make_npy_bytes(*args))
            write_json(file_path.with_suffix(".json"), self.metadatas[eid])
            row = dict(self.metadatas[eid])
            row.update(
                trajectory_path="episodes/" + eid + ".npz",
                trajectory_sha256=validator.sha256_file(file_path),
            )
            self.rows.append(row)
        (self.source_directory / "manifest.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in self.rows)
        )

    def runconvert(self):
        return wave_converter.convert(
            self.source_directory, self.destination_directory, self.registry_path
        )

    def test_end_to_end_preserves_source_and_annotations(self):
        before = {
            str(file_path): validator.sha256_file(file_path)
            for file_path in self.source_directory.rglob("*")
            if file_path.is_file()
        }
        report = self.runconvert()
        self.assertEqual(report["validation"]["status"], "passed")
        self.assertEqual(report["reference_available"], False)
        self.assertEqual(
            before,
            {
                str(file_path): validator.sha256_file(file_path)
                for file_path in self.source_directory.rglob("*")
                if file_path.is_file()
            },
        )
        for eid in self.arrays:
            arrays = validator.load_npz(
                self.destination_directory / "episodes" / (eid + ".npz")
            )
            episode_metadata = validator.read_json(
                self.destination_directory / "episodes" / (eid + ".json")
            )
            self.assertNotIn("reference_joint_pos_rad", arrays)
            self.assertNotIn("intent_id", arrays)
            self.assertEqual(list(arrays["time_s"].values), [0, 0.02, 0.04])
            self.assertEqual(arrays["visitor_position_xy_m"].shape, (3, 1, 2))
            self.assertEqual(
                list(arrays["measured_root_position_m"].values), [1, 2, 3] * 3
            )
            self.assertEqual(
                list(arrays["measured_root_quat_wxyz"].values), [1, 0, 0, 0] * 3
            )
            self.assertEqual(
                list(arrays["measured_root_ang_vel_rad_s"].values), [4, 5, 6] * 3
            )
            self.assertEqual(
                list(arrays["wrist_position_m"].values), [1, 2, 3, 4, 5, 6] * 3
            )
            self.assertEqual(
                episode_metadata["frames"]["measured_root_lin_vel_m_s"]["frame_id"],
                "world",
            )
            self.assertEqual(
                episode_metadata["frames"]["measured_root_ang_vel_rad_s"]["frame_id"],
                "pelvis",
            )
            self.assertEqual(
                episode_metadata["quality"], self.metadatas[eid]["quality"]
            )
            self.assertEqual(episode_metadata["group_id"], "visitor-0")
            self.assertEqual(
                episode_metadata["provenance"]["parameters"]["original_time_offset_s"],
                0.005,
            )
            with (
                zipfile.ZipFile(
                    self.source_directory / "episodes" / (eid + ".npz")
                ) as old,
                zipfile.ZipFile(
                    self.destination_directory / "episodes" / (eid + ".annotations.npz")
                ) as extra,
            ):
                for key in extra.namelist():
                    self.assertEqual(old.read(key), extra.read(key))
            self.assertEqual(
                set(episode_metadata["provenance"]["parameters"]["array_disposition"]),
                set(self.arrays[eid]),
            )
            text = (
                self.destination_directory / "episodes" / (eid + ".json")
            ).read_text()
            self.assertNotIn("attract_attention", text)
            self.assertNotIn("legacy_intents", text)

    def test_refuses_existing_destination(self):
        self.destination_directory.mkdir()
        (self.destination_directory / "keep").write_text("keep")
        with self.assertRaises(ValueError):
            self.runconvert()
        self.assertEqual((self.destination_directory / "keep").read_text(), "keep")

    def test_rejects_unknown_array_without_output(self):
        self.arrays["000-continue"]["unknown"] = ("<f8", (3,), [1, 2, 3])
        self.save_source()
        with self.assertRaises(ValueError):
            self.runconvert()
        self.assertFalse(self.destination_directory.exists())

    def test_hash_mismatch(self):
        self.rows[0]["trajectory_sha256"] = "0" * 64
        (self.source_directory / "manifest.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in self.rows)
        )
        with self.assertRaises(ValueError):
            self.runconvert()
        self.assertFalse(self.destination_directory.exists())

    def test_rejects_conflicting_label(self):
        self.metadatas["000-continue"]["intent"] = "beckon"
        self.save_source()
        with self.assertRaises(ValueError):
            self.runconvert()

    def test_bad_quaternion_rolls_back(self):
        self.arrays["000-continue"]["root_pose_wxyz_m"] = (
            "<f8",
            (3, 7),
            [0, 0, 1, 2, 0, 0, 0] * 3,
        )
        self.save_source()
        with self.assertRaises(ValueError):
            self.runconvert()
        self.assertFalse(self.destination_directory.exists())
        self.assertEqual(list(self.root.glob(".wave-convert-*")), [])

    def test_precision_loss_rejected(self):
        self.arrays["000-continue"]["joint_pos_rad"] = ("<f8", (3, 29), [1e100] * 87)
        self.save_source()
        with self.assertRaises((ValueError, OverflowError)):
            self.runconvert()
        self.assertFalse(self.destination_directory.exists())

    def test_annotation_hash_tampering(self):
        self.runconvert()
        file_path = self.destination_directory / "episodes/000-continue.annotations.npz"
        file_path.write_bytes(file_path.read_bytes() + b"tamper")
        self.assertEqual(
            validator.validate(
                self.destination_directory, DATASET_CONTRACT_PATH, self.registry_path
            )["status"],
            "failed",
        )

    def test_annotation_schema_tampering(self):
        self.runconvert()
        file_path = self.destination_directory / "wave_annotations.json"
        file_path.write_text(file_path.read_text() + " ")
        self.assertEqual(
            validator.validate(
                self.destination_directory, DATASET_CONTRACT_PATH, self.registry_path
            )["status"],
            "failed",
        )

    def test_reference_never_invented(self):
        self.runconvert()
        self.assertEqual(
            validator.read_json(self.destination_directory / "collection.json")[
                "record_type"
            ],
            "measured",
        )

    def test_native_time_jitter_preserved(self):
        self.arrays["000-continue"]["time_s"] = ("<f8", (3,), [0.005, 0.02, 0.04])
        self.save_source()
        self.runconvert()
        arrays = validator.load_npz(
            self.destination_directory / "episodes/000-continue.npz"
        )
        self.assertEqual(list(arrays["time_s"].values), [0, 0.015, 0.035])
        episode_metadata = validator.read_json(
            self.destination_directory / "episodes/000-continue.json"
        )
        self.assertEqual(
            episode_metadata["timing"]["sampling_mode"], "measured_timestamps"
        )

    def test_invalid_time_rejected(self):
        self.arrays["000-continue"]["time_s"] = ("<f8", (3,), [0.005, 0.02, 0.02])
        self.save_source()
        with self.assertRaises(ValueError):
            self.runconvert()

    def test_missing_visitor_coordinate_rejected(self):
        del self.arrays["000-continue"]["visitor_xy_world_m"]
        self.save_source()
        with self.assertRaises(ValueError):
            self.runconvert()

    def test_unknown_annotation_rejected_even_with_updated_hash(self):
        self.runconvert()
        file_path = self.destination_directory / "episodes/000-continue.annotations.npz"
        with zipfile.ZipFile(file_path, "a") as z:
            z.writestr("unknown.npy", make_npy_bytes("<f8", (3,), [0] * 3))
        epfile = self.destination_directory / "episodes/000-continue.json"
        episode_metadata = validator.read_json(epfile)
        episode_metadata["annotations"]["sha256"] = validator.sha256_file(file_path)
        write_json(epfile, episode_metadata)
        rows = [
            json.loads(x)
            for x in (self.destination_directory / "manifest.jsonl")
            .read_text()
            .splitlines()
        ]
        rows[0]["metadata_sha256"] = validator.sha256_file(epfile)
        (self.destination_directory / "manifest.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in rows)
        )
        self.assertEqual(
            validator.validate(
                self.destination_directory, DATASET_CONTRACT_PATH, self.registry_path
            )["status"],
            "failed",
        )

    def test_optional_mask_is_preserved(self):
        self.arrays["000-continue"]["shoulder_height_wave_mask"] = (
            "|b1",
            (3,),
            [True, False, True],
        )
        self.save_source()
        self.runconvert()
        arrays = validator.load_npz(
            self.destination_directory / "episodes/000-continue.annotations.npz"
        )
        self.assertEqual(list(arrays["shoulder_height_wave_mask"].values), [1, 0, 1])

    def test_source_destination_overlap_rejected(self):
        with self.assertRaises(ValueError):
            wave_converter.convert(
                self.source_directory,
                self.source_directory / "nested",
                self.registry_path,
            )

    def test_annotation_shape_rejected_after_rehash(self):
        self.runconvert()
        file_path = self.destination_directory / "episodes/000-continue.annotations.npz"
        with zipfile.ZipFile(file_path) as z:
            blobs = {n: z.read(n) for n in z.namelist()}
        blobs["visitor_range_m.npy"] = make_npy_bytes("<f8", (2,), [0, 0])
        with zipfile.ZipFile(file_path, "w") as z:
            for n, b in blobs.items():
                z.writestr(n, b)
        epfile = self.destination_directory / "episodes/000-continue.json"
        episode_metadata = validator.read_json(epfile)
        episode_metadata["annotations"]["sha256"] = validator.sha256_file(file_path)
        write_json(epfile, episode_metadata)
        rows = [
            json.loads(x)
            for x in (self.destination_directory / "manifest.jsonl")
            .read_text()
            .splitlines()
        ]
        rows[0]["metadata_sha256"] = validator.sha256_file(epfile)
        (self.destination_directory / "manifest.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in rows)
        )
        result = validator.validate(
            self.destination_directory, DATASET_CONTRACT_PATH, self.registry_path
        )
        self.assertEqual(result["status"], "failed")
        self.assertTrue(
            any("shape/dtype" in e for x in result["episodes"] for e in x["errors"])
        )


if __name__ == "__main__":
    unittest.main()
