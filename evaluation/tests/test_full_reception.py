"""Offline checks for the scripted visit and the measured approach handoff."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from common.scripts.json_files import read_json, write_json
from common.scripts.workspace import WORKSPACE_ROOT as ROOT
from evaluation.scripts.full_reception import Reception, review, transitions, validate_reception
from evaluation.scripts.planner_lead import validate_lead
from evaluation.scripts.scenarios import load_settings, validate_visitor


EXPERIMENT = ROOT / "evaluation/experiments/full_reception_v1"


class ReceptionTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(EXPERIMENT / "steady.yaml")
        self.visit = Reception(self.settings, (-1.56, 1.74), -1.57, 0.)
        self.state = SimpleNamespace(visitor=SimpleNamespace(x_m=2.05, y_m=0.),
                                     root_pose=(0., 0.), root_velocity=(0., 0.), torso_yaw=0.)

    def tick(self, t, supported=True):
        return self.visit.control(t, self.state, 0., supported)

    def test_all_registered_skills_and_both_visitor_paths(self):
        registered = read_json(ROOT / "data_collection/data/skills.json")
        for case in ("steady", "delayed"):
            settings = load_settings(EXPERIMENT / f"{case}.yaml")
            validate_lead(settings)
            validate_visitor(settings["visitor"], settings["duration_s"])
            self.assertTrue((ROOT / settings["scene"]).is_file())
            self.assertEqual({entry["skill_id"] for entry in registered["skills"]},
                             {entry["skill"] for entry in settings["skills"]})

    def test_reject_incomplete_timeline_incompatible_policy_and_jumps(self):
        visitor = dict(self.settings["visitor"], departure_keyframes_m=[[0, 4, 0]])
        for override in ({"reception": {}}, {"skills": self.settings["skills"][:-2]},
                         {"exhibit_sequence": "direct"}, {"visitor": visitor}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_reception(dict(self.settings, **override))

    def test_approach_requires_standing_facing_and_distance(self):
        for t, expected in [(0., "wait"), (2.4, "greet"), (8., "call"), (14., "rest")]:
            self.assertIsNone(self.tick(t))
            self.assertEqual(self.visit.phase, expected)
        self.assertEqual(self.tick(16.)[0], 1)
        self.state.root_pose = (1.15, 0.)
        self.tick(21.)
        self.tick(21.4, supported=False)
        self.state.torso_yaw = .5
        self.tick(22.)
        self.state.torso_yaw = 0.
        self.tick(22.5)
        self.assertEqual(self.visit.phase, "approach")
        self.assertIsNone(self.tick(23.1))
        self.assertEqual(self.visit.phase, "ready")
        self.visit.warming = True
        self.tick(25.)
        self.assertEqual(self.visit.phase, "ready")
        self.visit.warming = False
        for t, phase in ((26.7, "offer"), (30.6, "retract"), (33.3, "invite"), (39., "lower")):
            self.tick(t)
            self.assertEqual(self.visit.phase, phase)
        self.assertAlmostEqual(self.visit.invite_start, 33.3)
        self.assertEqual(self.tick(40.4)[0], 0)
        self.assertEqual(self.visit.phase, "depart")

    def test_twenty_ms_changes_use_both_wrists_and_one_switch_window(self):
        times = np.arange(300) * .005
        wrists = np.zeros((300, 2, 3))
        joints = np.zeros((300, 29))
        wrists[101:, 0, 2] = .02
        wrists[290:, 1, 0] = .10
        joints[101:, 14] = .035
        events = [dict(time_s=0., phase="wait"), dict(time_s=.5, phase="greet")]
        result = transitions(times, wrists, joints, events)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0]["wrist_step_cm"], 2.)
        self.assertAlmostEqual(result[0]["joint_step_rad"], .035)
        with self.assertRaises(ValueError):
            transitions(times[::2], wrists[::2], joints[::2], events)
        with self.assertRaises(ValueError):
            transitions(times, wrists, joints, events + [dict(time_s=5., phase="walk")])

    def test_review_needs_both_native_round_trips(self):
        phases = ["wait", "greet", "call", "approach", "offer", "retract", "invite", "walk",
                  "present", "goodbye", "end"]
        times = np.arange(400 * len(phases)) / 200.
        expected = ["streamed", "planner_motion", "streamed", "planner_motion", "streamed"]
        trial = dict(settings=self.settings, safety_passed=True, final_phase="end",
                     events=[dict(phase=name, time_s=i * 2.) for i, name in enumerate(phases)])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            write_json(folder / "visit_metrics.json", {"presentation_xy_m": [0., 0.]})
            np.savez(folder / "executed_trajectory.npz", time_s=times, phase=np.repeat(phases, 400),
                     qpos=np.zeros((len(times), 7)), joints=np.zeros((len(times), 29)),
                     wrist_height_m=np.ones((len(times), 2)), visitor_xy_yaw=np.ones((len(times), 3)),
                     left_wrist_xyz_torso_m=np.zeros((len(times), 3)),
                     right_wrist_xyz_torso_m=np.zeros((len(times), 3)))
            for modes in (expected, expected[:-2]):
                write_json(folder / "trial.json", dict(trial, native_modes=modes))
                report = review(folder)
                self.assertEqual(report["completed"], modes == expected)
                self.assertEqual(report["greet"]["complete_cycles"], 0)
                self.assertAlmostEqual(report["reach_cm"], 0.)

    def test_goodbye_follows_the_complete_presentation(self):
        self.visit.opening_index = 4
        self.visit.enter("present", 50.)
        for t, phase in ((65.9, "present"), (66., "finish"), (67.7, "goodbye"), (75.8, "end")):
            self.assertIsNone(self.tick(t))
            self.assertEqual(self.visit.phase, phase)
        self.assertAlmostEqual(self.visit.goodbye_start, 67.7)
