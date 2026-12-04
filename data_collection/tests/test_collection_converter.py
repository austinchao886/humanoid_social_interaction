import pathlib
import unittest

from data_collection.scripts.common.serialization import write_json
from data_collection.scripts.processing import convert_collection as collection_converter
from data_collection.tests import test_wave_converter as pilot
from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[1]


class CollectionConverterTests(unittest.TestCase):
    def setUp(self):
        self.fixture = pilot.WaveConverterTests()
        self.fixture.setUp()
        new = self.fixture.root / "wave_smoke_v1"
        self.fixture.source_directory.rename(new)
        self.fixture.source_directory = new
        self.destination_directory = self.fixture.root / "output"
        for arrays in self.fixture.arrays.values():
            arrays["shoulder_height_wave_mask"] = ("|b1", (3,), [True] * 3)
        self.fixture.save_source()
        reg = validator.read_json(self.fixture.registry_path)
        reg["skills"].append(
            {"skill_id": "beckon", "action_name": "Beckon the Visitor Closer"}
        )
        write_json(self.fixture.registry_path, reg)

    def tearDown(self):
        self.fixture.tearDown()

    def rename(self, name):
        new = self.fixture.root / name
        self.fixture.source_directory.rename(new)
        self.fixture.source_directory = new

    def runconvert(self):
        return collection_converter.convert(
            self.fixture.source_directory,
            self.destination_directory,
            self.fixture.registry_path,
        )

    def test_general_measured_conversion(self):
        self.assertEqual(self.runconvert()["validation"]["status"], "passed")

    def test_initial_unresolved_group(self):
        self.rename("wave_initial_v1")
        for eid in self.fixture.arrays:
            for k in [
                "left_wrist_xyz_torso_m",
                "elbows_xyz_torso_m",
                "hand_up_projections",
                "hand_forward_projections",
            ]:
                self.fixture.arrays[eid].pop(k)
            self.fixture.metadatas[eid].pop("group_id")
        self.fixture.save_source()
        self.assertEqual(self.runconvert()["validation"]["status"], "passed")
        self.assertEqual(
            validator.validate(
                self.destination_directory,
                collection_converter.CONTRACT,
                self.fixture.registry_path,
                True,
            )["status"],
            "failed",
        )

    def test_multiskill_schedule_and_per_frame_labels(self):
        self.rename("wave_to_beckon_v1")
        for eid in self.fixture.arrays:
            self.fixture.arrays[eid]["intent_command_id"] = (
                "<U33",
                (3,),
                [
                    "attract_attention_wave_right_hand",
                    "beckon_come_closer_both_hands",
                    "beckon_come_closer_both_hands",
                ],
            )
            self.fixture.arrays[eid]["intent_id"] = ("<U5", (), ["mixed"])
            meta = self.fixture.metadatas[eid]
            meta["intent"] = "mixed"
            meta["intention"] = "multi_intent"
            meta["intent_schedule"] = [
                {"time_s": 0, "intent": "attract_attention_wave_right_hand"},
                {"time_s": 0.025, "intent": "beckon_come_closer_both_hands"},
            ]
        self.fixture.save_source()
        self.runconvert()
        episode_metadata = validator.read_json(
            self.destination_directory / "episodes/000-continue.json"
        )
        self.assertEqual(
            [x["skill_id"] for x in episode_metadata["skill_schedule"]],
            ["wave_greet", "beckon"],
        )
        self.assertAlmostEqual(episode_metadata["skill_schedule"][1]["start_s"], 0.02)
        extra = validator.load_npz(
            self.destination_directory / "episodes/000-continue.annotations.npz"
        )
        self.assertEqual(
            list(extra["skill_command_id"].values), ["wave_greet", "beckon", "beckon"]
        )

    def test_unknown_field_rejected_without_output(self):
        self.fixture.arrays["000-continue"]["mystery"] = ("<f8", (3,), [0] * 3)
        self.fixture.save_source()
        with self.assertRaises(ValueError):
            self.runconvert()
        self.assertFalse(self.destination_directory.exists())

    def test_unknown_skill_rejected(self):
        self.fixture.metadatas["000-continue"]["intent"] = "unknown"
        self.fixture.save_source()
        with self.assertRaises(ValueError):
            self.runconvert()

    def test_recovery_pre_observation_separate_from_execution(self):
        self.rename("wave_greet_beckon_recovery_v2")
        for eid in self.fixture.arrays:
            arrays = self.fixture.arrays[eid]
            self.fixture.arrays[eid] = {
                "time_s": ("<f8", (3,), [0, 0.02, 0.04]),
                "physics_time_s": ("<f8", (3,), [1, 1.02, 1.04]),
                "joint_names": arrays["joint_names"],
                "observed_joint_pos_rad": arrays["joint_pos_rad"],
                "observed_joint_vel_rad_s": arrays["joint_vel_rad_s"],
                "observed_root_pose_wxyz_m": arrays["root_pose_wxyz_m"],
                "observed_root_velocity": arrays["root_velocity"],
                "visitor_position_m": arrays["visitor_xy_world_m"],
                "visitor_yaw_rad": arrays["visitor_yaw_world_rad"],
                "observed_visitor_velocity_m_s": arrays["visitor_velocity_world_m_s"],
                "visitor_id": ("<U2", (3,), ["v1"] * 3),
                "executed_joint_pos_rad": ("<f8", (3, 29), [0.9] * 87),
                "executed_root_pose_wxyz_m": arrays["root_pose_wxyz_m"],
                "sonic_reference": ("<f8", (3, 32), ([0.4] * 29 + [0, 0, 0]) * 3),
                "raw_model_reference": ("<f8", (3, 32), ([0.5] * 29 + [0, 0, 0]) * 3),
                "foot_contact": arrays["foot_contact"],
                "foot_sole_height_m": ("<f8", (3, 2), [0] * 6),
                "right_arm_reference_gain": ("<f8", (3,), [1] * 3),
            }
            self.fixture.metadatas[eid]["schedule"] = [
                {"time_s": 0, "intent": "attract_attention_wave_right_hand"}
            ]
        self.fixture.save_source()
        result = self.runconvert()
        self.assertEqual(result["validation"]["status"], "passed")
        core = validator.load_npz(
            self.destination_directory / "episodes/000-continue.npz"
        )
        extra = validator.load_npz(
            self.destination_directory / "episodes/000-continue.annotations.npz"
        )
        self.assertAlmostEqual(core["measured_joint_pos_rad"].values[0], 0.1, places=6)
        self.assertAlmostEqual(core["reference_joint_pos_rad"].values[0], 0.4, places=6)
        self.assertEqual(extra["executed_joint_pos_rad"].values[0], 0.9)
        self.assertEqual(
            validator.read_json(self.destination_directory / "collection.json")[
                "record_type"
            ],
            "paired",
        )


if __name__ == "__main__":
    unittest.main()
