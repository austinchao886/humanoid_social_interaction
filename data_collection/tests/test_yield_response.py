"""Check the response using measured state only, including latch and rearm behavior."""

import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("numpy") and importlib.util.find_spec("yaml"), "collection environment"
)
class YieldTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import yaml
        from pathlib import Path
        from data_collection.scripts.yield_response import YieldResponse

        self.np = np
        config = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / "config/config.yaml").read_text()
        )
        self.ctrl = YieldResponse(config["approach_yield"], 50)
        self.normal = (0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0)

    def command(
        self,
        visitor=(0.89, 0.0),
        velocity=(-0.085, 0.0),
        robot=(0.0, 0.0),
        robot_velocity=(0.0, 0.0),
    ):
        return self.ctrl.command(
            self.np.array(robot),
            self.np.array(visitor),
            self.np.array(velocity),
            self.np.array(robot_velocity),
            0.0,
            self.normal,
        )

    def test_back_up_inside_target_but_not_when_visitor_is_leaving(self):
        self.assertEqual(self.command(visitor=(0.94, 0.0))[0], 0)
        self.assertLess(self.command()[1][0], 0)
        self.assertEqual(self.ctrl.phase, "retreat")
        self.assertEqual(self.command(velocity=(0.085, 0.0))[0], 0)

    def test_finish_retreat_after_visitor_stops_and_brake_when_gap_opens(self):
        self.command(visitor=(0.81, 0.0), velocity=(0.0, 0.0))
        self.assertEqual(self.ctrl.phase, "retreat")

        result = self.command(visitor=(0.87, 0.0), velocity=(0.0, 0.0), robot_velocity=(-0.25, 0.0))
        self.assertEqual(self.ctrl.phase, "track")
        self.assertEqual(result[0], 0)

    def test_mirrored_courses_select_opposite_sides_and_hold_until_stopped(self):
        for offset in (-0.12, 0.12):
            for _ in range(12):
                self.command(visitor=(0.88, offset), velocity=(-0.27, 0.0))
            self.assertEqual(self.ctrl.phase, "sidestep")
            sign = self.np.sign(self.ctrl.normal[1])
            self.assertEqual(sign, -self.np.sign(offset))
            # The bearing has already reversed. Preserve the chosen side as the visitor continues.
            for _ in range(15):
                self.command(visitor=(-0.1, offset), velocity=(-0.27, 0.0), robot=(0.0, 1.4 * sign))
                self.assertEqual(self.ctrl.phase, "clear")
            for _ in range(65):
                self.command(visitor=(-0.1, offset), velocity=(0.0, 0.0), robot=(0.0, 1.4 * sign))
            self.assertIsNone(self.ctrl.origin)

    def test_slow_transient_recovers_but_persistent_encroachment_yields(self):
        for _ in range(25):
            self.command(visitor=(0.78, 0.0))
        self.assertEqual(self.ctrl.phase, "retreat")
        self.command(visitor=(0.85, 0.0))
        for _ in range(45):
            self.command(visitor=(0.78, 0.0))
        self.assertEqual(self.ctrl.phase, "sidestep")

    def test_tangential_pass_outside_lane_does_not_trigger(self):
        for _ in range(20):
            self.command(visitor=(0.70, 0.82), velocity=(-0.28, 0.0))
        self.assertIsNone(self.ctrl.origin)
