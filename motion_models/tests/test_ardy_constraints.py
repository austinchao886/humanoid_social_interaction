import unittest

import numpy as np

from motion_models.scripts.ardy_constraints import heading_targets


class ScheduleTests(unittest.TestCase):
    def test_right_turn_and_hold(self):
        targets = heading_targets(np.arange(4), [[0, 0], [2, -45]])
        np.testing.assert_allclose(targets, [0, -22.5, -45, -45])

    def test_bad_keyframes(self):
        for keys in ([], [[1, 0], [2, 10]], [[0, 0], [0, 20]], [[0, 0], [2, np.nan]]):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                heading_targets([0, 1], keys)
