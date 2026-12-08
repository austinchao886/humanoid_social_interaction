import unittest

import numpy as np

from data_collection.scripts.approach_takeover import ForwardStall


class TerminalStallTests(unittest.TestCase):
    def test_fast_retreat_does_not_trigger_until_the_learner_slows(self):
        visitor = np.array([2.0, 0.0])
        detector = ForwardStall(
            dict(
                speed_window_s=0.32,
                min_travel_m=0.05,
                moving_m_s=0.06,
                far_gap_m=1.0,
                slowing_m_s=0.035,
                minimum_closing_speed_m_s=-0.035,
            )
        )

        def observe(tick, position, eligible):
            detector.update(
                tick / 50, np.array([position, 0.0]), visitor, eligible=eligible
            )

        for tick in range(151):
            observe(tick, tick / 200, False)
        for tick in range(151, 171):
            observe(tick, 0.75 - (tick - 150) / 400, False)
        observe(171, 0.70, True)
        self.assertIsNone(detector.trigger)

        for tick in range(172, 200):
            observe(tick, 0.70, True)
        self.assertLessEqual(abs(detector.trigger["pre_speed_m_s"]), 0.035)
