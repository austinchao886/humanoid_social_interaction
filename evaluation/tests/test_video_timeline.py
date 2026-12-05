"""Regression tests for clipping and checkpoint synchronization on the simulation clock."""
from types import SimpleNamespace
import unittest

import numpy as np

from evaluation.scripts.video_recording import check_alignment, video_indices


class VideoTimelineTests(unittest.TestCase):
    def setUp(self):
        times = np.arange(1800) / 50
        self.recording = SimpleNamespace(
            times=times,
            sample_period=0.02,
            requested=np.where((times >= 12) & (times < 24), "beckon", "wave_greet"),
        )

    def test_clip_uses_original_timeline_and_excludes_end(self):
        indices = video_indices(self.recording, 10, 14)
        np.testing.assert_array_equal(indices, np.arange(500, 700, 2))
        self.assertEqual(self.recording.requested[indices[49]], "wave_greet")
        self.assertEqual(self.recording.requested[indices[50]], "beckon")

    def test_complete_recording_includes_last_video_frame(self):
        indices = video_indices(self.recording)
        np.testing.assert_array_equal(indices, np.arange(0, 1800, 2))
        with self.assertRaises(ValueError):
            video_indices(self.recording, 35, 37)

    def test_equal_frame_counts_can_hide_a_shifted_clock_or_command(self):
        shifted = SimpleNamespace(times=self.recording.times + 0.02, requested=self.recording.requested)
        with self.assertRaisesRegex(ValueError, "timestamps"):
            check_alignment(self.recording, shifted)
        delayed = SimpleNamespace(times=self.recording.times, requested=self.recording.requested.copy())
        delayed.requested[600] = "wave_greet"
        with self.assertRaisesRegex(ValueError, r"12\.00 s"):
            check_alignment(self.recording, delayed)
