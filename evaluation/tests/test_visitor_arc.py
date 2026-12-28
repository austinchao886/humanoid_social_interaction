import math
import unittest

from evaluation.scripts.approach_scores import score_arc
from evaluation.scripts.planner_approach import validate_settings
from evaluation.scripts.scenarios import ROOT, load_settings
from evaluation.scripts.visitor_arc import VisitorArc, validate_arc


CASES = ROOT / "evaluation/experiments/planner_bearing_v1"


class VisitorArcTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(CASES / "left45.yaml")
        self.config = self.settings["visitor"]["approach_arc"]

    def test_all_cases_reuse_the_follow_controller_and_mirror_entry(self):
        reference = load_settings(CASES.parent / "planner_follow_v1/visit.yaml")
        for side, sign in (("left", 1), ("right", -1)):
            for bearing in (45, 90, 135):
                settings = load_settings(CASES / f"{side}{bearing}.yaml")
                validate_settings(settings)

                config = settings["visitor"]["approach_arc"]
                self.assertEqual(settings["planner_approach"], reference["planner_approach"])
                self.assertEqual(config["bearing_deg"], sign * bearing)
                self.assertEqual(config["sweep_deg"], -sign * 90)

    def test_straight_line_relative_to_initial_torso(self):
        path = VisitorArc(self.config, (1., 2.), math.pi / 4)

        x, y, yaw = path.pose(2.)

        self.assertAlmostEqual(x, 1.)
        self.assertAlmostEqual(y, 2. + 2.1 - .25)
        self.assertAlmostEqual(yaw, 1.5 * math.pi)
        self.assertIsNone(path.start_s)

    def test_first_crossing_freezes_measured_pivot_and_preserves_position(self):
        for sweep in (90, -90):
            path = VisitorArc(dict(self.config, sweep_deg=sweep), (0., 0.), -math.pi / 4)
            path.observe(3., (.60, 0.), path.pose(3.)[:2])
            self.assertIsNone(path.start_s)
            before = path.pose(4.)
            pelvis = [.701, 0.]
            path.observe(4., pelvis, before[:2])
            pelvis[0] = 1.2
            path.observe(5., pelvis, path.pose(5.)[:2])

            self.assertEqual(path.start_s, 4.)
            self.assertAlmostEqual(path.radius, .899)
            self.assertEqual(path.pose(4.)[:2], before[:2])
            self.assertAlmostEqual(path.pose(13.)[0], .701)
            self.assertAlmostEqual(path.pose(13.)[1], math.copysign(.899, sweep))
            self.assertEqual(path.pose(13.), path.pose(18.))

    def test_arc_is_exclusive_and_rejects_impossible_inputs(self):
        for overrides in ({"speed_m_s": 0}, {"bearing_deg": math.inf}, {"start_m": .8},
                          {"arc_s": 30}, {"sweep_deg": 0}, {"sweep_deg": True}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_arc(dict(self.config, **overrides), 23.)
        for settings in (dict(self.settings, tracking_start_s=0),
                         dict(self.settings, visitor=dict(self.settings["visitor"], position_xy_m=[1, 0]))):
            with self.assertRaises(ValueError):
                validate_settings(settings)
        with self.assertRaises(ValueError):
            validate_settings(self.settings, handoff=True)

    def test_timestamp_rounding_keeps_the_boundary_sample_in_hold(self):
        rows = dict(time_s=[3.245, 12.240, 12.245, 12.250],
                    distance_m=[.9, .88, .79, .87], facing_error_deg=[0.] * 4)

        result = score_arc(rows, 3.245, 9., safe=True, target_m=.9)

        self.assertEqual(result["arc_end_s"], 12.245)
        self.assertEqual(result["arc"]["tracking_samples"], 2)
        self.assertTrue(result["arc"]["passed"])
        self.assertEqual(result["hold"]["initial_distance_m"], .79)
        self.assertEqual(result["hold"]["first_on_target_s"], 12.250)
        self.assertFalse(result["hold"]["passed"])

    def test_moving_window_excludes_hold_and_retains_transient_misses(self):
        rows = dict(time_s=[0., 1., 2., 3., 4.], distance_m=[2., .9, .78, .9, .9],
                    facing_error_deg=[90., 10., 16., 3., 1.])

        result = score_arc(rows, 1., 2., safe=True, target_m=.9)

        self.assertEqual(result["arc"]["tracking_samples"], 2)
        self.assertEqual(result["arc"]["joint_fraction"], .5)
        self.assertTrue(result["hold"]["passed"])
        self.assertEqual(result["joint_fraction"], .75)
        self.assertFalse(result["passed"])
        missing = score_arc(rows, None, 2., safe=False, target_m=.9)
        self.assertEqual(missing["failures"], ["trigger_not_reached", "safety"])
        short = score_arc(rows, 1., 4., safe=True, target_m=.9)
        self.assertIn("incomplete_arc", short["failures"])
