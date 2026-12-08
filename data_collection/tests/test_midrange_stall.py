import unittest

import numpy as np

from data_collection.scripts.approach_takeover import ForwardStall, MidrangeLandings


class MidrangeStallTests(unittest.TestCase):
    def test_pre_step_slowdown_does_not_latch_a_request(self):
        config = dict(
            speed_window_s=0.32,
            min_travel_m=0.05,
            moving_m_s=0.06,
            far_gap_m=1.25,
            slowing_m_s=0.035,
        )
        detector = ForwardStall(config)
        visitor = np.array([2.0, 0.0])
        for tick in range(100):
            detector.update(
                tick / 50, np.array([min(0.3 * tick / 50, 0.36), 0]), visitor, eligible=False
            )
        self.assertIsNone(detector.trigger)
        detector.update(2.0, np.array([0.36, 0]), visitor, eligible=True)
        self.assertAlmostEqual(detector.trigger["request_gap_m"], 1.64)

    def test_distance_and_alternating_footfalls_must_coincide(self):
        from types import SimpleNamespace

        limits = (1.4, 1.8)
        for total, streak, gap, expected in [
            (2, 2, 1.8, True),
            (3, 2, 1.4, True),
            (4, 3, 1.5, False),
            (2, 1, 1.7, False),
            (3, 3, 1.85, False),
        ]:
            counts = SimpleNamespace(landings=[None] * total, streak=streak)
            self.assertEqual(MidrangeLandings.ready(counts, gap, limits), expected)
