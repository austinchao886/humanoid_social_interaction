"""Verify startup augmentation preserves the supervised trajectory and visitor channels."""

import unittest
import numpy as np

from motion_models.scripts.slow_start import slow_start_windows


class SlowStartTests(unittest.TestCase):
    def test_only_selected_robot_histories_change(self):
        x = np.arange(3 * 7 * 86, dtype=np.float32).reshape(3, 7, 86)
        original = x.copy()
        y = np.ones((3, 12, 32))
        c = np.zeros((3, 12, 9))
        times = np.array([0.0, 1.0, 2.0])
        settings = {"interval_s": [0.5, 2.0], "motion_scales": [0.5, 0.75]}
        inputs, targets, conditions = slow_start_windows(x, y, c, times, x[0, 0], settings)
        rows = np.array([0, 1, 2, 1, 1])
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(inputs[:3], original)
        np.testing.assert_array_equal(inputs[..., 67:], x[rows, ..., 67:])
        for i, scale in enumerate(settings["motion_scales"]):
            np.testing.assert_allclose(
                inputs[3 + i, :, :67], x[0, 0, :67] + scale * (x[1, :, :67] - x[0, 0, :67])
            )
        np.testing.assert_array_equal(targets, y[rows])
        np.testing.assert_array_equal(conditions, c[rows])
