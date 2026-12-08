import unittest
from unittest.mock import patch

import numpy as np

from evaluation.scripts.approach_scores import segment_footfalls


class SegmentFootfallTests(unittest.TestCase):
    def test_only_active_approach_ticks_reach_scorer_and_times_are_relative(self):
        times = np.arange(10) / 200
        trace = {"time_s": times, "qpos": np.zeros((10, 7)), "visitor_xy_yaw": np.ones((10, 3)),
                 "contact": np.zeros(10, bool), "accepted_skill": np.asarray(
                     ["wave_greet"] * 3 + ["approach_visitor"] * 5 + ["beckon"] * 2)}
        trace["contact"][8] = True
        events = [{"time_s": .01, "forward_m": .02}, {"time_s": .02, "forward_m": .04}]
        with patch("evaluation.scripts.forward_landings.forward_landings", return_value={"events": events}) as scorer:
            score = segment_footfalls(trace, .01, .04, "scene")
        np.testing.assert_allclose(scorer.call_args.args[0]["time_s"], times[3:8] - .01)
        self.assertEqual(score["first_forward_landing"], events[1])
        self.assertEqual(score["contact_samples"], 0)
        self.assertEqual(segment_footfalls(trace, 0, .01, "scene")["status"], "skill_not_active")
        trace["time_s"][5] += .001
        with self.assertRaisesRegex(ValueError, "200 Hz"):
            segment_footfalls(trace, .01, .04, "scene")

