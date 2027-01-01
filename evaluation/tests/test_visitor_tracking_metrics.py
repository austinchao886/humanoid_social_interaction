import unittest

import numpy as np

from evaluation.scripts.visitor_tracking_metrics import activity, angular_error, draw_compass, raised_ranges, tracking


class TrackingTests(unittest.TestCase):
    def test_lag_and_wrap(self):
        t = np.arange(250) / 25
        xy = np.column_stack([np.full_like(t, 2), 2 - .5 * t])
        angle = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
        frames = dict(root_m=np.zeros((250, 3)), torso_deg=np.roll(angle, 5),
                      right_wrist_torso_m=np.zeros((250, 3)), left_wrist_torso_m=np.zeros((250, 3)),
                      wrist_above_shoulder_m=t, left_wrist_above_shoulder_m=t)
        scores = tracking(t, frames, xy)
        self.assertAlmostEqual(scores["best_offset_s"], .2)
        self.assertEqual(scores["left_activity"], 0)
        self.assertEqual(angular_error(-179, 179), 2)

    def test_elevated_motion_and_compass(self):
        t = np.arange(100) / 25
        self.assertEqual(activity(t, t, t), 1)
        self.assertEqual(activity(t, t, t - 10), 0)
        view = np.zeros((448, 640, 3), dtype=np.uint8)
        draw_compass(view, 45, -45)
        self.assertTrue(view.any())

    def test_lowered_samples_do_not_inflate_wrist_range(self):
        times = np.arange(4) / 25
        lateral = np.array([0., .04, .20, .01])
        heights = np.array([0., -.10, -.11, -.20])
        np.testing.assert_allclose(raised_ranges(times, lateral, heights), .04)
        self.assertEqual(activity(times, lateral, heights), 0)
