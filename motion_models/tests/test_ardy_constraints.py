import unittest

import numpy as np

from motion_models.scripts.ardy_constraints import heading_targets, visitor_targets


class ScheduleTests(unittest.TestCase):
    def test_right_turn_and_hold(self):
        targets = heading_targets(np.arange(4), [[0, 0], [2, -45]])
        np.testing.assert_allclose(targets, [0, -22.5, -45, -45])

    def test_bad_keyframes(self):
        for keys in ([], [[1, 0], [2, 10]], [[0, 0], [0, 20]], [[0, 0], [2, np.nan]]):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                heading_targets([0, 1], keys)

    def test_visitor_bearing_after_interpolation(self):
        xy, angles = visitor_targets(np.arange(11), [[0, 2, 2], [1, 2, 2], [9, 2, -2]])
        np.testing.assert_allclose(xy[3], [2, 1])
        np.testing.assert_allclose(angles[[0, 3, 5, 9, 10]], [45, 26.565051, 0, -45, -45])
        for invalid in ([[0, 2], [1, 2]], [[0, 0, 0], [1, 2, 2]], [[0, 1, 2], [0, 2, 1]]):
            with self.assertRaises(ValueError):
                visitor_targets([0, 1], invalid)
