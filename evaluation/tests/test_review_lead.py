"""Check playback timing and panel composition without a graphics context."""
import unittest

import numpy as np

from evaluation.scripts.review_lead import compose, frame_indices, sequence_metrics


class TestReviewLead(unittest.TestCase):
    def test_sequence_unwraps_turn_and_measures_both_wrists_over_20_ms(self):
        times = np.arange(2001) / 200
        yaw = np.deg2rad(np.where(times < 4.5, 179., -179.))
        wrists = np.zeros((len(times), 2, 3))
        wrists[:, 1, 0] = .5 * times
        events = [dict(phase=name, time_s=i + 2.) for i, name in enumerate(
            ("lower", "depart", "arrive", "settle", "present", "finish"))]
        metrics = sequence_metrics(times, yaw, wrists, events)
        self.assertAlmostEqual(metrics["turn_deg"], 2.)
        self.assertAlmostEqual(metrics["transfer_step_cm"], 1.)
        self.assertFalse(sequence_metrics(times, yaw, wrists, events[:-1])["completed"])
        events[-1]["time_s"] = 2.
        with self.assertRaises(ValueError):
            sequence_metrics(times, yaw, wrists, events)

    def test_real_time(self):
        self.assertEqual(list(frame_indices(np.arange(17) / 200)), [0, 8, 16])
        with self.assertRaises(ValueError):
            frame_indices(np.array([0., .005, .015]))

    def test_separate_views_and_progress(self):
        wide = np.full((640, 960, 3), 10, np.uint8)
        close = np.full((640, 544, 3), 90, np.uint8)
        rgb = compose(wide, close, "look_back", 5., 10., 1.6)
        self.assertEqual(rgb.shape, (708, 1504, 3))
        np.testing.assert_array_equal(rgb[68:, :960], wide)
        np.testing.assert_array_equal(rgb[68:, 960:], close)
        self.assertFalse(np.array_equal(rgb[67, 0], rgb[67, -1]))
