import math
from pathlib import Path
import unittest

import mujoco

from execution_backend.sim.scripts.visitor import SimVisitor


SCENE = Path(__file__).resolve().parents[1] / "scenes/g1_visitor.xml"


class SimVisitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE))

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        self.visitor = SimVisitor(self.model, self.data)

    def test_turn_in_place_keeps_position_and_rotates_facing_marker(self):
        self.visitor.set_pose(x_m=1.5, y_m=0.75, yaw_rad=0.0)
        mujoco.mj_step(self.model, self.data)
        before = self.visitor.read_pose()
        marker_x_before = self.data.site("visitor_facing").xpos[0]

        self.visitor.set_pose(x_m=before.x_m, y_m=before.y_m, yaw_rad=math.pi)
        mujoco.mj_step(self.model, self.data)
        after = self.visitor.read_pose()
        marker_x_after = self.data.site("visitor_facing").xpos[0]

        self.assertEqual((before.x_m, before.y_m), (1.5, 0.75))
        self.assertEqual((after.x_m, after.y_m), (before.x_m, before.y_m))
        self.assertAlmostEqual(before.yaw_rad, 0.0)
        self.assertAlmostEqual(abs(after.yaw_rad), math.pi)
        self.assertGreater(marker_x_before, before.x_m)
        self.assertLess(marker_x_after, after.x_m)

    def test_invalid_pose_leaves_current_pose_intact(self):
        before = self.visitor.read_pose()
        with self.assertRaises(ValueError):
            self.visitor.set_pose(x_m=2.0, y_m=float("nan"), yaw_rad=0.0)
        self.assertEqual(self.visitor.read_pose(), before)
