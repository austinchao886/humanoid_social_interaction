"""Regression tests for independent pose axes and expiring operator key input."""
import math
from pathlib import Path
import tempfile
import time
import unittest

from evaluation.scripts.manual import ManualControls, write_json


class VisitorControlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        settings = {"visitor": {"position_xy_m": [2, 0], "yaw_keyframes_deg": [[0, 180]]}}
        self.controls = ManualControls(self.folder, settings)

    def write_control(self, *, revision, pose, keys, until):
        write_json(self.folder / "control.json", {
            "skill": "beckon", "pose_revision": revision, "pose": pose,
            "keys": keys, "keys_until": until,
        })

    def test_turn_holds_position_and_new_absolute_pose_applies_once(self):
        self.write_control(revision=1, pose=[1.5, .4, 0], keys=["q"], until=time.monotonic() + 1)
        skill, position, angle = self.controls.inputs(.1)
        self.assertEqual(skill, "beckon")
        self.assertEqual(position, (1.5, .4))
        self.assertAlmostEqual(math.degrees(angle), 9)
        _, position, angle = self.controls.inputs(.1)
        self.assertEqual(position, (1.5, .4))
        self.assertAlmostEqual(math.degrees(angle), 18)

    def test_expired_keys_cannot_keep_moving_after_browser_disconnect(self):
        self.write_control(revision=0, pose=[2, 0, 180], keys=["w", "e"], until=time.monotonic() - 1)
        _, position, angle = self.controls.inputs(.1)
        self.assertEqual(position, (2, 0))
        self.assertAlmostEqual(angle, math.pi)
