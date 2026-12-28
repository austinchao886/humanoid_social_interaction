import unittest

import numpy as np

from evaluation.scripts.compare_ardy_online import timing


class TimingTest(unittest.TestCase):
    def test_short_last_chunk_has_its_own_budget(self):
        updates = [dict(frame=0, frames=4, compute_s=.12, heading_deg=45),
                   dict(frame=4, frames=1, compute_s=.08, heading_deg=0)]
        result = timing(np.arange(5) / 25, [45, 25, 15, 5, 0], updates)
        self.assertEqual(result["missed_budgets"], 1)

    def test_rejects_wrong_bearing_or_missing_frames(self):
        update = dict(frame=0, frames=2, compute_s=.01, heading_deg=0)
        for angles in ([45, 0], [0, 0, 0]):
            with self.assertRaises(ValueError):
                timing(np.arange(len(angles)) / 25, angles, [update])
