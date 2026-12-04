import csv
import pathlib
import tempfile
import unittest
import zipfile

from data_collection.scripts.common.paths import DATASET_CONTRACT_PATH
from data_collection.scripts.common.robot import G1_JOINT_NAMES
from data_collection.scripts.common.serialization import write_json
from data_collection.scripts.processing import (
    normalize_reference_collections as reference_converter,
)
from data_collection.tests.test_contract import make_npy_bytes
from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[1]


class ReferenceCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.registry_path = self.root / "skills.json"
        write_json(
            self.registry_path,
            {
                "registry_id": "skills",
                "registry_version": "1",
                "skills": [
                    {"skill_id": "beckon", "action_name": "Beckon"},
                    {"skill_id": "wave_greet", "action_name": "Wave"},
                ],
            },
        )
        self.source_directory = self.root / "edited"
        self.source_directory.mkdir()
        self.destination_directory = self.root / "output"

    def tearDown(self):
        self.temp.cleanup()

    def descriptor(self):
        write_json(
            self.source_directory / "asset.json",
            {
                "files": {
                    file_path.name: validator.sha256_file(file_path)
                    for file_path in self.source_directory.iterdir()
                    if file_path.name != "asset.json"
                },
                "provenance": {"sources": []},
            },
        )

    def beckon(self):
        with (self.source_directory / "source.csv").open("w") as csv_file:
            csv.writer(csv_file).writerows([[0, 0, 0.8, 1, 0, 0, 0] + [0.1] * 29] * 3)
        write_json(self.source_directory / "generation.json", {"source_fps": 30})
        (self.source_directory / "source.npz").write_bytes(
            b"original source payload preserved, not reinterpreted as qpos"
        )
        self.descriptor()

    def arms(self):
        with zipfile.ZipFile(self.source_directory / "arm_cycles.npz", "w") as z:
            z.writestr("neutral.npy", make_npy_bytes("<f4", (14,), [0.2] * 14))
            z.writestr(
                "cycle.npy",
                make_npy_bytes(
                    "<f4", (2, 101, 14), [0.1] * (101 * 14) + [0.3] * (101 * 14)
                ),
            )
        self.descriptor()
        definition = self.root / "conditioning.py"
        definition.write_text(
            "INTENTS=(WAVE,BECKON)\nPERIODS=np.array([13.8/16,1.5])\nnp.linspace(0.,2*np.pi,self.cycle.shape[1])\ncheckpoint['initial_pose'][15:29]\n"
        )
        return definition

    def test_csv_reference_collection(self):
        self.beckon()
        before = {
            file_path.name: validator.sha256_file(file_path)
            for file_path in self.source_directory.iterdir()
        }
        result = reference_converter.build(
            self.source_directory,
            self.destination_directory,
            self.registry_path,
            "beckon",
        )
        self.assertEqual(result["validation"]["status"], "passed")
        arrays = validator.load_npz(
            self.destination_directory / "episodes/beckon_reference_000.npz"
        )
        self.assertEqual(arrays["reference_joint_pos_rad"].shape, (3, 29))
        self.assertNotIn("measured_joint_pos_rad", arrays)
        self.assertEqual(
            before,
            {
                file_path.name: validator.sha256_file(file_path)
                for file_path in self.source_directory.iterdir()
            },
        )
        self.assertTrue((self.destination_directory / "provenance/source.npz").exists())
        self.assertFalse((self.destination_directory / "asset.json").exists())

    def test_arm_cycles_are_partial_reference_episodes(self):
        definition = self.arms()
        result = reference_converter.build(
            self.source_directory,
            self.destination_directory,
            self.registry_path,
            "arms",
            definition,
        )
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(len(result["episodes"]), 2)
        for label, period in [("wave_greet", 13.8 / 16), ("beckon", 1.5)]:
            arrays = validator.load_npz(
                self.destination_directory / "episodes" / (label + "_cycle_000.npz")
            )
            self.assertEqual(arrays["reference_joint_pos_rad"].shape, (101, 14))
            self.assertEqual(list(arrays["joint_names"].values), G1_JOINT_NAMES[15:29])
            self.assertAlmostEqual(arrays["time_s"].values[-1], period)
            self.assertNotIn("reference_root_position_m", arrays)
        collection_metadata = validator.read_json(
            self.destination_directory / "collection.json"
        )
        self.assertEqual(
            len(
                collection_metadata["generation"]["parameters"]["neutral_joint_pos_rad"]
            ),
            14,
        )
        self.assertEqual(
            validator.validate(
                self.destination_directory,
                DATASET_CONTRACT_PATH,
                self.registry_path,
                True,
            )["status"],
            "failed",
        )

    def test_missing_arm_definition_rejected(self):
        self.arms()
        with self.assertRaises(ValueError):
            reference_converter.build(
                self.source_directory,
                self.destination_directory,
                self.registry_path,
                "arms",
            )
        self.assertFalse(self.destination_directory.exists())

    def test_unknown_csv_shape_rejected(self):
        self.beckon()
        (self.source_directory / "source.csv").write_text("1,2\n3,4\n")
        self.descriptor()
        with self.assertRaises(ValueError):
            reference_converter.build(
                self.source_directory,
                self.destination_directory,
                self.registry_path,
                "beckon",
            )

    def test_existing_destination_preserved(self):
        self.beckon()
        self.destination_directory.mkdir()
        with self.assertRaises(ValueError):
            reference_converter.build(
                self.source_directory,
                self.destination_directory,
                self.registry_path,
                "beckon",
            )

    def test_bad_root_quaternion_rolls_back(self):
        self.beckon()
        with (self.source_directory / "source.csv").open("w") as csv_file:
            csv.writer(csv_file).writerows([[0, 0, 0.8, 2, 0, 0, 0] + [0.1] * 29] * 3)
        self.descriptor()
        with self.assertRaises(ValueError):
            reference_converter.build(
                self.source_directory,
                self.destination_directory,
                self.registry_path,
                "beckon",
            )
        self.assertFalse(self.destination_directory.exists())


if __name__ == "__main__":
    unittest.main()
