import math
import os
import tempfile
import unittest
from pathlib import Path

from evaluation.scripts.approach_scores import score_tracking
from evaluation.scripts.planner_approach import validate_settings
from evaluation.scripts.scenarios import ROOT, load_settings, prepare_trial, review_mode
from evaluation.scripts.visitor_following import TARGET_M, VisitorFollower


SCENARIO = ROOT / "evaluation/experiments/planner_follow_v1/visit.yaml"


class VisitorFollowingTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(SCENARIO)
        self.cfg = self.settings["planner_approach"]
        self.controller = VisitorFollower(0., self.cfg)

    def test_normal_entry_point_preserves_follow_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            previous = Path.cwd()
            try:
                os.chdir(folder)
                output = prepare_trial(SCENARIO, None, None)
                self.assertEqual(load_settings(output / "scenario.yaml"), self.settings)
            finally:
                os.chdir(previous)
        self.assertEqual(review_mode(self.settings), "planner_approach")

    def test_scenarios_change_only_the_requested_speed_limit(self):
        for name in ("visit", "near"):
            base = load_settings(SCENARIO.with_name(f"{name}.yaml"))
            limited = load_settings(SCENARIO.with_name(f"{name}_limited.yaml"))

            validate_settings(base)
            validate_settings(limited)
            self.assertLess(limited["planner_approach"]["max_speed_m_s"],
                            base["planner_approach"]["max_speed_m_s"])
            base["planner_approach"]["max_speed_m_s"] = limited["planner_approach"]["max_speed_m_s"]
            self.assertEqual(base, limited)

    def test_following_requires_a_complete_scenario_and_excludes_handoff(self):
        for missing in ("visitor", "tracking_start_s"):
            incomplete = self.settings.copy()
            del incomplete[missing]
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                validate_settings(incomplete)

        handoff = dict(self.settings, planner_handoff=True, checkpoint="motion_models/outputs/test")
        with self.assertRaisesRegex(ValueError, "without a handoff"):
            validate_settings(handoff, handoff=True)

    def test_moving_visitor_changes_direction_before_leaving_band(self):
        def first_step(delta):
            follower = VisitorFollower(0., self.cfg)
            follower.command(0., (0, 0), (0, 0), (.9, 0), 0.)
            return follower.command(.1, (0, 0), (0, 0), (.9 + delta, 0), 0.)

        incoming = first_step(-.025)
        receding = first_step(.025)

        for command, sign in [(incoming, -1), (receding, 1)]:
            mode, movement, facing, speed = command
            self.assertEqual(mode, 1)
            self.assertAlmostEqual(movement[0], sign)
            self.assertAlmostEqual(facing[0], 1.)
            self.assertGreater(speed, 0.)
            self.assertLessEqual(speed, self.cfg["max_speed_m_s"])

    def test_reversal_does_not_wait_for_command_hold(self):
        forward = self.controller.command(0., (0., 0.), (0., 0.), (1.01, 0.), 0.)
        reverse = self.controller.command(.1, (0., 0.), (.2, 0.), (.97, 0.), 0.)

        self.assertGreater(forward[1][0], 0.)
        self.assertLess(reverse[1][0], 0.)
        self.assertGreater(reverse[2][0], 0.)

    def test_restart_after_holding_and_stop_again(self):
        def tick(i, distance):
            return self.controller.command(i * .02, (0, 0), (0, 0), (distance, 0), 0.)

        self.assertEqual(tick(0, .9)[0], 0)
        for start in [1, 101]:
            self.assertEqual(tick(start, 1.2)[0], 1)
            for i in range(start + 1, start + 100):
                result = tick(i, .9)
            self.assertEqual(result[0], 0)
            self.assertEqual(result[3], 0.)

    def test_facing_tracks_both_sides_in_planner_entry_frame(self):
        for side in [-1, 1]:
            yaw = math.pi / 2
            follower = VisitorFollower(yaw, self.cfg)
            command = follower.command(0, [0, 0], [0, 0], [-.3 * side, 1.3], yaw)

            _, movement, facing, _ = command
            self.assertGreater(movement[0], 0.)
            self.assertGreater(side * facing[1], 0.)
            self.assertAlmostEqual(math.hypot(*facing), 1.)

    def test_out_of_order_measurements_and_invalid_scenarios(self):
        self.controller.command(0., [0, 0], [0, 0], [.9, 0], 0.)
        with self.assertRaises(ValueError):
            self.controller.command(0., [0, 0], [0, 0], [.9, 0], 0.)

        validate_settings(self.settings)
        for start in [-.1, self.settings["duration_s"], math.nan, True]:
            with self.subTest(start=start), self.assertRaises(ValueError):
                validate_settings(dict(self.settings, tracking_start_s=start))

        visitor = dict(self.settings["visitor"], position_keyframes_m=[[0, 3., 0.]])
        with self.assertRaises(ValueError):
            validate_settings(dict(self.settings, visitor=visitor))

    def test_scoring_includes_transient_misses_and_pre_tracking_safety(self):
        rows = dict(time_s=[0., 1., 2., 3.], distance_m=[2., .8, 1., .9],
                    facing_error_deg=[45., -15., 15., 0.])
        self.assertTrue(score_tracking(rows, 1., safe=True, target_m=TARGET_M)["passed"])
        self.assertFalse(score_tracking(rows, 1., safe=False, target_m=TARGET_M)["passed"])
        self.assertFalse(score_tracking(rows, 4., safe=True, target_m=TARGET_M)["passed"])

        rows["distance_m"][1] = .79
        rows["facing_error_deg"][2] = -16.
        result = score_tracking(rows, 1., safe=True, target_m=TARGET_M)
        self.assertEqual(result["failures"], ["distance", "facing"])
        self.assertAlmostEqual(result["joint_fraction"], 1 / 3)
