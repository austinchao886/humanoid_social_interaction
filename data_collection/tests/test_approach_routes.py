"""Exercise the angular release latch and the sign of the radial velocity command."""

import importlib.util
import math
from types import SimpleNamespace
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("numpy") and importlib.util.find_spec("yaml"),
    "requires collection runtime",
)
class RouteTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from data_collection.scripts.approach_route import TurnFirst

        self.np = np
        self.cfg = dict(
            turn_dwell_s=0.20,
            turn_release_deg=12,
            turn_lead_rad=0.55,
            desired_distance_m=0.9,
            distance_gain_s_inv=0.95,
            braking_horizon_s=0.45,
            incoming_lead_s=0.12,
            minimum_walk_speed_m_s=0.21,
            speed_limit_m_s=0.3,
            max_retreat_gait_m_s=0.48,
        )
        self.teacher = TurnFirst(self.cfg, 50)
        self.state = SimpleNamespace(root_pose=np.zeros(7), torso_yaw=math.radians(-70))
        self.normal = (1, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.22)

    def send(self, distance=2, visitor_velocity=0):
        return self.teacher.command(
            self.state,
            self.np.array([distance, 0.0]),
            self.np.array([visitor_velocity, 0.0]),
            self.np.zeros(2),
            self.normal,
        )

    def test_requires_contiguous_alignment_before_translation(self):
        self.assertEqual(self.send()[3], 0.0)
        self.state.torso_yaw = 0
        for _ in range(9):
            self.assertEqual(self.send()[3], 0.0)
        self.state.torso_yaw = math.radians(30)
        self.assertEqual(self.send()[3], 0.0)
        self.state.torso_yaw = 0
        for _ in range(9):
            self.assertEqual(self.send()[3], 0.0)
        self.assertEqual(self.send(), self.normal)

    def test_retreats_before_undershooting_when_visitor_is_closing(self):
        self.teacher.released = True
        mode, move, face, speed = self.send(distance=0.94, visitor_velocity=-0.15)
        self.assertEqual(mode, 1)
        self.assertLess(move[0], 0.0)
        self.assertGreater(face[0], 0.0)
        self.assertGreater(speed, 0.0)
