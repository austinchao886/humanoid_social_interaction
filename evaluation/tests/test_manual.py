"""Regression tests for independent pose axes and expiring operator key input."""
from array import array
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

from common.scripts.json_files import write_json
from evaluation.scripts.manual import ManualControls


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

    def test_web_updates_use_the_measured_snapshot(self):
        self.write_control(revision=1, pose=[1.5, 0.4, 0], keys=[], until=0)
        self.controls.inputs(.02)
        measured = SimpleNamespace(
            root_pose=[2, 3, 0.8, 1, 0, 0, 0],
            visitor=SimpleNamespace(x_m=1.5, y_m=0.4, yaw_rad=math.pi),
            torso_yaw=math.pi / 2,
            qpos=array("d", [2, 3, 0.8]),
            wrists={"right": array("d", [1, 2, 3])},
        )
        self.controls.update(5, .1, measured, SimpleNamespace(active_skill="beckon"))

        live = json.loads((self.folder / "live.json").read_text())
        self.assertEqual(live["visitor"], [1.5, 0.4, 180])
        self.assertEqual(live["robot"], [2, 3, 90])
        self.assertEqual(live["qpos"], measured.qpos.tolist())
        self.assertEqual(live["last_wrist_m"], [1, 2, 3])
