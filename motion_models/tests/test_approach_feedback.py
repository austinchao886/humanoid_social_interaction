import unittest
from types import SimpleNamespace

import numpy as np
import yaml
from pathlib import Path

from motion_models.scripts.approach_feedback import ApproachFeedback
from motion_models.scripts.masked_inference import Reference


class ApproachFeedbackTests(unittest.TestCase):
    def setUp(self):
        workspace = Path(__file__).resolve().parents[2]
        self.cfg = yaml.safe_load((workspace / "evaluation/config/config.yaml").read_text())[
            "approach_feedback_settings"
        ]
        self.names = [
            f"{side}_{joint}_joint"
            for side in ("left", "right")
            for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
        self.names += ["waist_yaw_joint"] + [f"joint{i}" for i in range(16)]
        self.policy = SimpleNamespace(
            neutral=np.zeros(32), warmup_ticks=0, limits=np.tile([-3.0, 3.0], (29, 1))
        )
        self.root = np.array([0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0])

    def reference(self, tick):
        pose = np.zeros((61, 32))
        pose[:, :12] = 0.16 + 0.03 * np.sin((np.arange(61) + tick)[:, None] * 0.1)
        rate = np.gradient(pose[:, :29], axis=0) * 50
        return Reference(
            pose[0],
            rate[0],
            tick,
            pose if tick % 10 == 0 else None,
            rate if tick % 10 == 0 else None,
        )

    def test_lateral_feedback_preserves_requested_leg_poses_and_publication_ticks(self):
        processor = ApproachFeedback(self.cfg, "lateral", self.policy, self.names)
        for tick in range(40):
            raw = self.reference(tick)
            ref = processor.update(raw, tick, self.root, np.zeros(6), [1.0, 0.45], 0.0)
            self.assertEqual(ref.future_pose is None, raw.future_pose is None)
            if raw.future_pose is not None:
                np.testing.assert_allclose(ref.future_pose[:, :12], raw.future_pose[:, :12])
                self.assertTrue(np.isfinite(ref.future_velocity).all())
        self.assertGreater(ref.pose[12], 0.01)

    def test_open_gap_damps_motion_smoothly_toward_standing(self):
        processor = ApproachFeedback(self.cfg, "retreat", self.policy, self.names)
        weights = []
        for tick in range(90):
            processor.update(self.reference(tick), tick, self.root, np.zeros(6), [1.02, 0.0], 0.0)
            weights.append(processor.weight)
        self.assertLess(weights[-1], 0.01)
        self.assertLess(max(abs(np.diff(weights))), 0.15)
        for tick in range(90, 150):
            processor.update(self.reference(tick), tick, self.root, np.zeros(6), [0.70, 0.0], 0.0)
        self.assertGreater(processor.weight, 0.95)

    def test_terminal_correction_releases_inside_deadband(self):
        processor = ApproachFeedback(self.cfg, "retreat", self.policy, self.names)
        for tick in range(50):
            processor.update(self.reference(tick), tick, self.root, np.zeros(6), [0.77, 0.0], 0.0)
        self.assertTrue(processor.recovering)
        self.assertGreater(processor.recovery_weight, 0.8)
        for tick in range(50, 150):
            processor.update(self.reference(tick), tick, self.root, np.zeros(6), [0.9, 0.0], 0.0)
        self.assertFalse(processor.recovering)
        self.assertLess(processor.recovery_weight, 0.01)
