import unittest

import numpy as np

from motion_models.scripts.ardy_online import forecast, validate_scale, windows


class OnlineTest(unittest.TestCase):
    def test_reads_only_current_sample_and_clips_tail(self):
        reads = []

        def observe(frame):
            reads.append(frame)
            return 1, 1 if frame == 0 else -1

        stream = windows(10, 4, 4, 8, observe)
        start, take, xy = next(stream)
        self.assertEqual((start, take), (0, 4))
        np.testing.assert_array_equal(xy, [1, 1])
        self.assertEqual(reads, [0])
        self.assertEqual([(i, n) for i, n, _ in stream], [(4, 4), (8, 2)])
        self.assertEqual(reads, [0, 4, 8])

    def test_invalid_stride(self):
        for stride in (0, -4, 2, 12, 4.0):
            with self.subTest(stride=stride), self.assertRaises(ValueError):
                next(windows(20, stride, 4, 8, lambda frame: (1, 0)))

    def test_forecast_uses_xy_and_starts_at_current_sample(self):
        xy = np.array([2., 0.])
        previous = np.array([2., 2.])
        headings = forecast(xy, previous, 2, 3)
        np.testing.assert_allclose(headings, [0, -26.565051, -45])

    def test_initial_and_stationary_windows_hold_bearing(self):
        xy = np.array([2., 2.])
        for previous in (None, xy):
            np.testing.assert_allclose(forecast(xy, previous, 12, 52), 45)

    def test_undefined_prediction(self):
        with self.assertRaises(ValueError):
            forecast(np.array([1., 0.]), np.array([2., 0.]), 1, 2)

    def test_scale_applies_to_world_velocity_before_bearing(self):
        xy = np.array([1., 0.])
        previous = np.array([1., 1.])
        for scale in (0, .25, .5, .75, 1):
            validate_scale(scale, True)
            expected = [0, -np.degrees(np.arctan(scale))]
            np.testing.assert_allclose(forecast(xy, previous, 1, 2, scale), expected)

    def test_invalid_scale(self):
        for scale in (-1, 1.1, True, "50%", float("nan")):
            with self.assertRaises(ValueError):
                validate_scale(scale, True)
        with self.assertRaises(ValueError):
            validate_scale(.5, False)
