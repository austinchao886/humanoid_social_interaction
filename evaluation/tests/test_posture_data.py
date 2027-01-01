"""Check the scoring prerequisites used by both scripted and manual trials."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.scripts.common.robot import G1_JOINT_NAMES
from evaluation.scripts.posture_metrics import posture_examples, switch_latencies


class PostureDataTests(unittest.TestCase):
    def setUp(self):
        self.write_examples(G1_JOINT_NAMES)

    def write_examples(self, joint_names):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        manifest = self.root / "data/datasets/wave_greet_beckon_recovery_v2/manifest.jsonl"
        manifest.parent.mkdir(parents=True)
        rows = []
        for skill in ("wave_greet", "beckon"):
            for split in ("train", "val"):
                name = f"{skill}_{split}"
                metadata = {
                    "skill_schedule": [{"skill_id": skill}],
                    "provenance": {"parameters": {"source_metadata": {"recovery": None}}},
                }
                (self.root / f"{name}.json").write_text(json.dumps(metadata))
                positions = np.zeros((10, len(joint_names)))
                arm = [i for i, joint in enumerate(joint_names) if "shoulder" in joint or "elbow" in joint or "wrist" in joint]
                positions[:, arm] = float(skill == "beckon")
                np.savez(self.root / f"{name}.npz", time_s=np.arange(10), joint_names=np.array(joint_names),
                         measured_joint_pos_rad=positions)
                rows.append({"split": split, "metadata_path": f"{name}.json", "trajectory_path": f"{name}.npz"})
        manifest.write_text("\n".join(json.dumps(row) for row in rows))

    def test_complete_reference(self):
        midpoint, direction, accuracy = posture_examples(self.root)
        np.testing.assert_array_equal(midpoint, np.full(14, 0.5))
        np.testing.assert_array_equal(direction, np.ones(14))
        self.assertEqual(accuracy, {"wave_greet": 1.0, "beckon": 1.0})

    def test_reports_partial_copy(self):
        (self.root / "beckon_val.npz").unlink()
        with self.assertRaisesRegex(ValueError, r"beckon_val\.npz"):
            posture_examples(self.root)

    def test_rejects_missing_validation_samples(self):
        np.savez(self.root / "wave_greet_val.npz", time_s=np.arange(4), joint_names=np.array(G1_JOINT_NAMES),
                 measured_joint_pos_rad=np.zeros((4, 29)))
        with self.assertRaisesRegex(ValueError, "validation posture samples for wave_greet"):
            posture_examples(self.root)

    def test_arm_joints_are_selected_by_name_not_column(self):
        reordered = tuple(reversed(G1_JOINT_NAMES))
        self.write_examples(reordered)

        midpoint, direction, accuracy = posture_examples(self.root)

        np.testing.assert_array_equal(midpoint, np.full(14, 0.5))
        np.testing.assert_array_equal(direction, np.ones(14))
        self.assertEqual(accuracy, {"wave_greet": 1.0, "beckon": 1.0})

    def test_greet_to_goodbye_is_not_a_posture_change(self):
        timeline = [{"time_s": 0., "intent": "wave_greet"}, {"time_s": 1., "intent": "wave_goodbye"}]
        rows = switch_latencies({"time_s": np.arange(100) / 50}, None, None, timeline)
        self.assertEqual(rows, [{"at_s": 1., "posture_latency_s": None, "status": "not_applicable"}])

    def test_switch_latency_reads_trial_arms_by_name(self):
        reordered = tuple(reversed(G1_JOINT_NAMES))
        times = np.arange(200) / 50
        positions = np.zeros((200, 29))
        arm = [i for i, joint in enumerate(reordered) if "shoulder" in joint or "elbow" in joint or "wrist" in joint]
        positions[100:, arm] = 1.0
        trial = {"time_s": times, "joint_pos_rad": positions, "joint_names": np.array(reordered)}
        timeline = [{"time_s": 0.0, "intent": "wave_greet"}, {"time_s": 1.0, "intent": "beckon"}]

        rows = switch_latencies(trial, np.full(14, 0.5), np.ones(14), timeline)

        self.assertAlmostEqual(rows[0]["posture_latency_s"], 1.0)
