import unittest
from pathlib import Path

import numpy as np

from evaluation.scripts.compare_ardy_sonic import compare, joint_errors


class TrackingTests(unittest.TestCase):
    def test_alignment_preserves_unshifted_error(self):
        names = ["hip_" + str(i) for i in range(12)] + ["arm_" + str(i) for i in range(17)]
        expected = np.zeros((100, 29))
        expected[40:50, 12] = np.pi / 2
        result = joint_errors(names, expected, np.roll(expected, 3, axis=0))

        self.assertEqual(result["alignment_ms"], 60)
        self.assertEqual(result["leg_rmse_deg"], 0)
        self.assertAlmostEqual(result["upper_rmse_deg"], 90 * np.sqrt(6 / 1700))

    def test_missing_frames(self):
        with self.assertRaises(ValueError):
            joint_errors([], np.zeros((100, 29)), np.zeros((99, 29)))

    def test_duplicate_runs(self):
        with self.assertRaises(ValueError):
            compare(None, None, [Path("run")] * 3, None)
