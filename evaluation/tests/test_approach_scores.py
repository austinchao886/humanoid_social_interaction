"""Regression checks for approach commands embedded between two gestures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evaluation.scripts.approach_scores import measure_hold
from evaluation.scripts.inspect_trial import inspect


class ApproachScoresTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(14 * 50) / 50
        angle = np.deg2rad(-179)
        target = [.9 * np.cos(angle), .9 * np.sin(angle), 0.]
        self.trace = dict(time_s=self.time, qpos=np.zeros((len(self.time), 7)),
                          torso_yaw=np.full(len(self.time), np.deg2rad(179)),
                          visitor_xy_yaw=np.tile(target, (len(self.time), 1)))

    def test_final_hold_uses_torso_and_not_the_next_gesture(self):
        self.trace["torso_yaw"][self.time >= 10] = 0
        scored = measure_hold(self.trace, 6, 10, 50)
        self.assertTrue(scored["distance_and_facing_passed"])
        self.assertAlmostEqual(scored["terminal_max_facing_error_deg"], 2)
        self.assertAlmostEqual(scored["final_distance_m"], .9)

    def test_one_bad_distance_or_heading_sample_fails(self):
        self.trace["visitor_xy_yaw"][450, :2] *= 1.3
        self.trace["torso_yaw"][449] = 0
        scored = measure_hold(self.trace, 6, 10, 50)
        self.assertFalse(scored["distance_in_band"])
        self.assertFalse(scored["facing_in_band"])
        self.assertFalse(scored["distance_and_facing_passed"])

    def test_incomplete_missing_or_inactive_hold_cannot_pass(self):
        for trace, start, end, status in [
            (self.trace, 8.5, 10, "incomplete_hold"),
            (self.trace, 6, 15, "incomplete_hold"),
            ({k: np.delete(v, 400, 0) for k, v in self.trace.items()}, 6, 10, "incomplete_hold"),
            ({k: np.delete(v, 450, 0) for k, v in self.trace.items()}, 6, 10, "incomplete_hold"),
            ({k: v for k, v in self.trace.items() if k != "torso_yaw"}, 6, 10, "missing_torso_yaw"),
            ({**self.trace, "accepted_skill": np.full(len(self.time), "beckon")}, 6, 10, "skill_not_active"),
        ]:
            with self.subTest(status=status):
                scores = measure_hold(trace, start, end, 50)
                self.assertEqual(scores["status"], status)
                self.assertIsNone(scores["distance_and_facing_passed"])

    def test_mixed_trial_inspector_dispatches_each_segment(self):
        skills = [{"time_s": 0, "skill": "wave_greet"}, {"time_s": 6, "skill": "approach_visitor"},
                  {"time_s": 10, "skill": "beckon"}]
        xy = np.column_stack([np.sin(self.time * 6), np.cos(self.time * 6), self.time * 0])
        active = np.where(self.time < 6, "wave_greet", np.where(self.time < 10, "approach_visitor", "beckon"))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "executed_trajectory.npz", **self.trace, accepted_skill=active,
                     requested_skill=active, right_wrist_xyz_torso_m=xy, left_wrist_xyz_torso_m=xy,
                     right_wrist_height_above_shoulder_m=np.zeros(len(xy)))
            (folder / "trial.json").write_text(json.dumps({"nominal_hz": 50, "settings": {
                "skills": skills, "duration_s": 14, "visitor": {"yaw_keyframes_deg": [[0, 0]]}}}))
            result = inspect(folder)
            self.assertTrue((folder / "wrist_scores.json").is_file())
        wave, approach, beckon = result["segments"]
        self.assertIn("peak_times_s", wave)
        self.assertTrue(approach["distance_and_facing_passed"])
        self.assertIn("left_sweep_cm", beckon)
        self.assertEqual([s["status"] for s in result["switches"]], ["not_applicable"] * 2)
