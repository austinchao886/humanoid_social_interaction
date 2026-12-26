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


class PosterSceneTests(unittest.TestCase):
    def test_world_markers_and_physical_stand_preserve_the_visitor_scene_layout(self):
        base = mujoco.MjModel.from_xml_path(str(SCENE))
        model = mujoco.MjModel.from_xml_path(str(SCENE.with_name("g1_poster.xml")))

        self.assertEqual((model.nq, model.nv, model.nmocap), (base.nq, base.nv, base.nmocap))
        self.assertEqual(list(model.site("visit_area").size[:2]), [5, 5])
        self.assertEqual(list(model.site("presentation").pos[:2]), [2.5, 0])
        self.assertEqual(list(model.site("presentation").quat), [1, 0, 0, 0])
        self.assertEqual(list(model.site("poster_target").pos), [3.975, 0, 1.4])
        zone = model.site("exclusion")
        base_geom = model.geom("stand_base")
        for axis in (0, 1):
            self.assertEqual(zone.pos[axis], base_geom.pos[axis])
            self.assertAlmostEqual(zone.size[axis] - base_geom.size[axis], .5)
        for name in ("stand_base", "stand_post", "stand_poster"):
            self.assertNotEqual(model.geom(name).contype[0], 0)

    def test_reception_target_faces_the_visitor_and_spot_faces_the_stand(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE.with_name("g1_reception.xml")))
        poster = model.geom("stand_poster")
        target = model.site("poster_target")
        zone = model.site("exclusion")
        spot = model.site("presentation")

        self.assertEqual(list(poster.pos[:2]), [-4, 0])
        self.assertAlmostEqual(target.pos[0], poster.pos[0] + poster.size[0])
        self.assertEqual(list(target.pos[1:]), [0, 1.4])
        self.assertEqual(list(spot.quat), [0, 0, 0, 1])
        self.assertLess(zone.pos[0] + zone.size[0], spot.pos[0])
        self.assertLess(spot.pos[0], model.qpos0[0])
        self.assertLess(model.qpos0[0], model.body("evaluation_visitor").pos[0])
        for name in ("stand_base", "stand_post", "stand_poster"):
            geom = model.geom(name)
            self.assertEqual(list(geom.pos[:2]), list(zone.pos[:2]))
            self.assertNotEqual(geom.contype[0], 0)
