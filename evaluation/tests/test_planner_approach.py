import math
import unittest

from evaluation.scripts.planner_approach import Approach, assess, pelvis_yaw, validate_settings


CONFIG = {
    "max_speed_m_s": 0.45,
    "min_speed_m_s": 0.15,
    "distance_gain_s_inv": 1.0,
    "braking_horizon_s": 0.45,
    "stop_buffer_m": 0.015,
}


def observations(distances, *, speeds=None, contacts=None, support=None):
    count = len(distances)
    return {
        "time_s": [tick * 0.5 for tick in range(count)],
        "distance_m": distances,
        "pelvis_speed_m_s": speeds if speeds is not None else [0.0] * count,
        "collision": contacts if contacts is not None else [False] * count,
        "both_feet_supported": support if support is not None else [True] * count,
    }


class PlannerApproachTests(unittest.TestCase):
    def test_command_decelerates_in_handover_frame_and_latches_idle(self):
        yaw = pelvis_yaw([math.sqrt(0.5), 0, 0, math.sqrt(0.5)])
        approach = Approach([0, 2], yaw, CONFIG)

        far = approach.command(0, [0, 0], [0, 0])
        near = approach.command(1, [0, 0.8], [0, 0.2])
        idle = approach.command(2, [0, 1.0], [0, 0.25])
        drift = approach.command(3, [0, 0.7], [0, 0])

        self.assertEqual(far[0], 1)
        self.assertAlmostEqual(far[1][0], 1.0)
        self.assertAlmostEqual(far[1][1], 0.0)
        self.assertEqual(far[3], 0.45)
        self.assertEqual(near[0], 1)
        self.assertAlmostEqual(near[3], 0.21)
        self.assertEqual(idle, drift)
        self.assertEqual((idle[0], idle[1], idle[3]), (0, [0.0] * 3, 0.0))
        self.assertEqual(approach.stop_s, 2)

    def test_scoring_reports_exact_two_second_terminal_hold(self):
        rows = observations([2.0, 0.96, 0.95, 0.9, 0.89, 0.88, 0.87])

        metrics = assess(rows, 0.5)

        self.assertTrue(metrics["passed"])
        self.assertEqual(metrics["failures"], [])
        self.assertEqual(metrics["initial_distance_m"], 2.0)
        self.assertEqual(metrics["minimum_distance_m"], 0.87)
        self.assertEqual(metrics["final_distance_m"], 0.87)
        self.assertEqual(metrics["stop_command_s"], 0.5)
        self.assertEqual(metrics["stop_distance_m"], 0.96)
        self.assertEqual(metrics["settled_interval_s"], [1.0, 3.0])
        self.assertEqual(metrics["settled_duration_s"], 2.0)

    def test_crossing_speed_or_swinging_foot_interrupts_hold(self):
        distances = [2.0, 0.92, 0.91, 0.90, 0.89, 0.89]
        cases = [
            observations(distances, speeds=[0, 0, 0, .1, 0, 0]),
            observations(distances, support=[True, True, True, False, True, True]),
            observations([2.0, 0.92, 0.91, 0.96, 0.89, 0.89]),
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                self.assertEqual(assess(rows, 0.5)["failures"], ["did_not_settle"])
        self.assertFalse(assess(observations(distances), None)["passed"])

    def test_failure_classification(self):
        missed = assess(observations([2.0, 1.0]), 0.5)
        overshot = assess(observations([2.0, 0.90, 0.84], contacts=[False, False, True]), 0.5, fell=True)

        self.assertEqual(missed["failures"], ["did_not_reach"])
        self.assertEqual(overshot["failures"], ["collision", "fall", "overshot"])

    def test_settings_reject_manual_policy_visitor_and_invalid_braking(self):
        settings = {
            "skills": [{"time_s": 0, "skill": "approach_visitor"}],
            "duration_s": 12.0,
            "planner_approach": CONFIG,
        }
        validate_settings(settings)

        for changes in (
            {"mode": "manual"}, {"checkpoint": "weights.pt"}, {"visitor": {}},
            {"duration_s": 2.0}, {"planner_approach": {**CONFIG, "braking_horizon_s": math.nan}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_settings({**settings, **changes})

    def test_handoff_requires_a_workspace_checkpoint(self):
        settings = {
            "skills": [{"time_s": 0, "skill": "approach_visitor"}],
            "duration_s": 30.0,
            "planner_approach": CONFIG,
            "planner_handoff": True,
            "checkpoint": "motion_models/outputs/example/checkpoint.pt",
        }

        validate_settings(settings, handoff=True)

        for path in ("", "/tmp/checkpoint.pt", "motion_models/outputs/../checkpoint.pt"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Handoff requires"):
                validate_settings({**settings, "checkpoint": path}, handoff=True)
