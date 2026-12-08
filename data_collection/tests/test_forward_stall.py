import unittest
import numpy as np

from data_collection.scripts.approach_takeover import ForwardStall


class ForwardStallTests(unittest.TestCase):
    def detector(self):
        return ForwardStall(
            dict(
                speed_window_s=0.32,
                min_travel_m=0.05,
                moving_m_s=0.06,
                slowing_m_s=0.035,
                far_gap_m=1.25,
            )
        )

    def test_trigger_after_forward_motion_slows(self):
        detector = self.detector()
        visitor = np.array([2.0, 0.0])
        for tick in range(31):
            time = tick / 50
            detector.update(time, np.array([0.20 * time, 0.0]), visitor)
        self.assertIsNone(detector.trigger)
        for tick in range(31, 80):
            detector.update(tick / 50, np.array([0.12, 0]), visitor)
        self.assertGreater(detector.trigger["request_s"], 0.60)
        self.assertAlmostEqual(detector.trigger["pre_progress_m"], 0.12)
        self.assertLessEqual(detector.trigger["pre_speed_m_s"], 0.035)

    def test_stationary_or_receding_robot_cannot_trigger(self):
        for rate in (0, -0.2):
            detector = self.detector()
            for tick in range(100):
                detector.update(tick / 50, np.array([rate * tick / 50, 0.0]), np.array([2.0, 0.0]))
            self.assertIsNone(detector.trigger)
