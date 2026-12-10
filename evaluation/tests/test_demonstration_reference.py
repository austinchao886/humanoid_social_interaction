"""A replayed demonstration must use the same named frames as its footage."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evaluation.scripts.demonstration_reference import DemonstrationReference


class DemonstrationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "demo.npz"
        self.names = [f"joint_{i}" for i in range(29)]
        self.fields = dict(skill_id="invite_to_exhibit", joint_names=self.names,
                           time_s=np.arange(20)/50, reference_joint_pos_rad=np.zeros((20, 29)),
                           reference_joint_vel_rad_s=np.full((20, 29), .2),
                           reference_root_quat_wxyz=np.tile([1., 0., 0., 0.], (20, 1)))

    def load(self):
        np.savez(self.path, **self.fields)
        return DemonstrationReference(self.path, self.names, "invite_to_exhibit", .4)

    def test_window_uses_recorded_rates_and_holds_final_pose(self):
        replay = self.load()
        packet = replay.step(skill="invite_to_exhibit").trajectory_window(self.names)
        self.assertEqual(packet["first_frame"], replay.warmup_ticks)
        np.testing.assert_allclose(packet["joint_vel_rad_s"][:20], .2)
        np.testing.assert_allclose(packet["joint_vel_rad_s"][20:], 0)
        self.assertIsNone(replay.step(skill="invite_to_exhibit").trajectory_window(self.names))

    def test_mismatched_clip_rejected(self):
        for key, invalid in (("joint_names", self.names[::-1]), ("skill_id", "beckon"),
                             ("time_s", np.arange(20) / 30)):
            with self.subTest(key=key):
                previous = self.fields[key]
                self.fields[key] = invalid
                with self.assertRaises(ValueError):
                    self.load()
                self.fields[key] = previous
