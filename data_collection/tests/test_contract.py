import json
import pathlib
import struct
import tempfile
import unittest
import zipfile

from data_collection.scripts.validation import validate_dataset as validator

P = pathlib.Path(__file__).resolve().parents[1]


def make_npy_bytes(dtype, shape, values):
    header = repr({"descr": dtype, "fortran_order": False, "shape": shape}).encode()
    header += b" " * ((-(10 + len(header) + 1)) % 64) + b"\n"
    if dtype[1] == "U":
        raw = b"".join(
            x.ljust(int(dtype[2:]), "\0").encode("utf-32-le") for x in values
        )
    else:
        raw = struct.pack(
            "<" + {"f4": "f", "f8": "d", "b1": "?"}[dtype[1:]] * len(values), *values
        )
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + raw


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temporary_directory.name)
        (self.root / "episodes").mkdir()
        self.contract_path = P / "contracts/dataset/1.0.0/contract.json"
        self.registry_path = self.root / "skills.json"
        self.write(
            self.registry_path,
            {
                "registry_id": "test",
                "registry_version": "1",
                "skills": [{"skill_id": "wave_greet", "action_name": "Wave"}],
            },
        )
        self.write(
            self.root / "robot.json", {"robot_model": "test", "joint_names": ["joint1"]}
        )
        prov = {
            "sources": [{"uri": "source:test", "sha256": "0" * 64}],
            "steps": [{"program": "fixture", "version": "1"}],
            "parameters": {},
        }
        self.collection_metadata = {
            "collection_id": "fixture",
            "contract": {
                "id": "humanoid_motion_dataset",
                "version": "1.0.0",
                "sha256": validator.sha256_file(self.contract_path),
            },
            "skill_registry": {
                "id": "test",
                "version": "1",
                "sha256": validator.sha256_file(self.registry_path),
            },
            "skill_ids": ["wave_greet"],
            "record_type": "measured",
            "robot_spec": {
                "path": "robot.json",
                "sha256": validator.sha256_file(self.root / "robot.json"),
            },
            "created_at": "2026-12-03T00:00:00Z",
            "generation": prov,
            "grouping_policy": {
                "id": "source_session",
                "description": "Shared session stays together",
            },
        }
        self.episode_metadata = {
            "episode_id": "one",
            "collection_id": "fixture",
            "skill_schedule": [{"start_s": 0, "end_s": 0.04, "skill_id": "wave_greet"}],
            "provenance": prov,
            "group_id": "session1",
            "timing": {
                "time_basis": "episode_relative_seconds",
                "nominal_hz": 50,
                "alignment": "single_stream",
            },
            "validation": {
                "status": "pending",
                "validator_version": "1.0.0",
                "validated_at": None,
            },
        }
        self.arrays = {
            "time_s": ("<f8", (2,), [0, 0.02]),
            "joint_names": ("<U6", (1,), ["joint1"]),
            "measured_joint_pos_rad": ("<f4", (2, 1), [0, 0.1]),
        }

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write(self, file_path, d):
        file_path.write_text(json.dumps(d))

    def runcheck(self, training=False):
        self.write(self.root / "collection.json", self.collection_metadata)
        self.write(self.root / "episodes/one.json", self.episode_metadata)
        with zipfile.ZipFile(self.root / "episodes/one.npz", "w") as z:
            for k, args in self.arrays.items():
                z.writestr(k + ".npy", make_npy_bytes(*args))
        row = {
            "episode_id": "one",
            "trajectory_path": "episodes/one.npz",
            "trajectory_sha256": validator.sha256_file(self.root / "episodes/one.npz"),
            "metadata_path": "episodes/one.json",
            "metadata_sha256": validator.sha256_file(self.root / "episodes/one.json"),
        }
        self.write(self.root / "manifest.jsonl", row)
        return validator.validate(
            self.root, self.contract_path, self.registry_path, training
        )

    def test_valid_measured(self):
        self.assertEqual(self.runcheck()["status"], "passed")

    def test_reference_not_required_for_measured(self):
        self.assertEqual(self.runcheck()["status"], "passed")

    def test_paired_missing_reference_and_evidence(self):
        self.collection_metadata["record_type"] = "paired"
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_valid_paired(self):
        self.collection_metadata["record_type"] = "paired"
        self.episode_metadata["timing"].update(
            alignment="reference_at_t_measured_at_t",
            alignment_evidence="Fixture sampled on same clock before physics step",
        )
        self.arrays["reference_joint_pos_rad"] = ("<f4", (2, 1), [0.1, 0.2])
        self.assertEqual(self.runcheck()["status"], "passed")

    def test_nonmonotonic_time(self):
        self.arrays["time_s"] = ("<f8", (2,), [0, 0])
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_wrong_dtype(self):
        self.arrays["measured_joint_pos_rad"] = ("<f8", (2, 1), [0, 0.1])
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_wrong_joint_order(self):
        self.arrays["joint_names"] = ("<U6", (1,), ["joint2"])
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_nan_core(self):
        self.arrays["measured_joint_pos_rad"] = ("<f4", (2, 1), [0, float("nan")])
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_optional_nan_with_mask(self):
        self.arrays["measured_joint_vel_rad_s"] = ("<f4", (2, 1), [0, float("nan")])
        self.arrays["measured_joint_vel_rad_s_valid"] = ("|b1", (2, 1), [True, False])
        self.assertEqual(self.runcheck()["status"], "passed")

    def test_infinity_even_if_masked(self):
        self.arrays["measured_joint_vel_rad_s"] = ("<f4", (2, 1), [0, float("inf")])
        self.arrays["measured_joint_vel_rad_s_valid"] = ("|b1", (2, 1), [True, False])
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_unresolved_group_storage_only(self):
        self.episode_metadata["group_id"] = None
        self.assertEqual(self.runcheck()["status"], "passed")
        self.assertEqual(self.runcheck(True)["status"], "failed")

    def test_unknown_old_label(self):
        self.episode_metadata["intent"] = "old"
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_unknown_array(self):
        self.arrays["intent_id"] = ("<f4", (), [1])
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_contract_hash(self):
        self.collection_metadata["contract"]["sha256"] = "0" * 64
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_metadata_hash(self):
        self.runcheck()
        (self.root / "episodes/one.json").write_text(
            (self.root / "episodes/one.json").read_text() + " "
        )
        self.assertEqual(
            validator.validate(self.root, self.contract_path, self.registry_path)[
                "status"
            ],
            "failed",
        )

    def test_frame_required(self):
        self.arrays["measured_root_position_m"] = ("<f4", (2, 3), [0] * 6)
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_path_escape(self):
        with self.assertRaises(ValueError):
            validator.resolve_contained_path(self.root, "../escape.npz")

    def test_empty_manifest(self):
        self.runcheck()
        (self.root / "manifest.jsonl").write_text("")
        self.assertEqual(
            validator.validate(self.root, self.contract_path, self.registry_path)[
                "status"
            ],
            "failed",
        )

    def test_legacy_collection_json_still_inventoried(self):
        self.runcheck()
        file_path = self.root / "data/processed/wave_greet/test"
        file_path.mkdir(parents=True)
        (file_path / "collection.json").write_text('{"name":"old"}')
        (file_path / "manifest.jsonl").write_text(
            json.dumps({"episode_id": "old", "trajectory_path": "missing.npz"})
        )
        result = validator.audit(self.root, self.contract_path, self.registry_path)[
            "collections"
        ][0]
        self.assertEqual(result["episode_count"], 1)
        self.assertEqual(result["missing_files"], ["old"])

    def test_nonfinite_json(self):
        self.assertTrue(validator.validate_metadata(float("nan"), {"type": "number"}))

    def test_wrong_shape(self):
        self.arrays["measured_joint_pos_rad"] = ("<f4", (1, 2), [0, 0.1])
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_unknown_skill(self):
        self.episode_metadata["skill_schedule"][0]["skill_id"] = "unregistered"
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_quaternion_norm(self):
        self.episode_metadata["frames"] = {
            "measured_root_quat_wxyz": {
                "frame_id": "world",
                "axes": "right-handed x forward y left z up",
            }
        }
        self.arrays["measured_root_quat_wxyz"] = (
            "<f4",
            (2, 4),
            [2, 0, 0, 0, 1, 0, 0, 0],
        )
        self.assertEqual(self.runcheck()["status"], "failed")

    def add_visitor(self):
        self.arrays["visitor_ids"] = ("<U2", (1,), ["v1"])
        self.arrays["visitor_position_xy_m"] = ("<f4", (2, 1, 2), [1, 2, 1, 2])
        self.arrays["visitor_velocity_xy_m_s"] = ("<f4", (2, 1, 2), [0, 0, 0, 0])
        self.arrays["visitor_yaw_rad"] = ("<f4", (2, 1), [0, 0])
        self.episode_metadata["frames"] = {
            k: {"frame_id": "world", "axes": "right-handed XY plane, Z up"}
            for k in [
                "visitor_position_xy_m",
                "visitor_velocity_xy_m_s",
                "visitor_yaw_rad",
            ]
        }

    def test_valid_2d_visitor(self):
        self.add_visitor()
        self.assertEqual(self.runcheck()["status"], "passed")

    def test_reject_3d_visitor_shape(self):
        self.add_visitor()
        self.arrays["visitor_position_xy_m"] = ("<f4", (2, 1, 3), [1, 2, 0, 1, 2, 0])
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_reject_previous_visitor_field_name(self):
        self.add_visitor()
        self.arrays["visitor_position_m"] = self.arrays.pop("visitor_position_xy_m")
        self.assertEqual(self.runcheck()["status"], "failed")

    def test_visitor_requires_ids(self):
        self.add_visitor()
        del self.arrays["visitor_ids"]
        self.assertEqual(self.runcheck()["status"], "failed")


if __name__ == "__main__":
    unittest.main()
