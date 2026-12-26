"""Offline checks of poster visit inputs and shared event scoring."""

import csv
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree

from common.scripts.json_files import read_json
from evaluation.scripts.poster_visit import (
    POSTER_SCENE, RECEPTION_SCENE, SIDE_SCENES, VisitTrace, clearance, invitation_review_side,
)
from evaluation.scripts.scenarios import ROOT, load_settings, prepare_trial, review_mode


EXPERIMENT = ROOT / "evaluation/experiments/poster_visit_v1"
RECEPTION = EXPERIMENT.parent / "reception_v1"


def fixture(path=POSTER_SCENE):
    scene = ElementTree.parse(ROOT / path)

    def site(name):
        marker = scene.find(f".//site[@name='{name}']")
        return SimpleNamespace(pos=list(map(float, marker.get("pos").split())),
                               size=list(map(float, marker.get("size").split())),
                               quat=list(map(float, marker.get("quat", "1 0 0 0").split())))

    names = ["evaluation_visitor_proxy", "stand_post", "stand_poster", "stand_base"]
    model = SimpleNamespace(site=site, geom=lambda name: SimpleNamespace(id=names.index(name)),
                            nbody=4, body_parentid=[0, 0, 1, 0], geom_bodyid=[0, 0, 0, 0, 0, 2, 3])
    return SimpleNamespace(model=model, floor=4, feet={1}, data=SimpleNamespace(contact=[]))


def state(x=0, y=0, yaw=0):
    visitor = SimpleNamespace(x_m=2, y_m=0, yaw_rad=math.pi)
    return SimpleNamespace(root_pose=[x, y, 0.8], joints=[0., 0.], visitor=visitor, torso_yaw=yaw)


class PosterVisitTests(unittest.TestCase):
    def test_only_rear_poster_follows_measured_turn_for_arm_and_foot_review(self):
        self.assertEqual(invitation_review_side(RECEPTION_SCENE, "right", 88.43), "left")
        self.assertEqual(invitation_review_side(RECEPTION_SCENE, "left", -89), "right")
        self.assertEqual(invitation_review_side(RECEPTION_SCENE, "right", 0), "right")
        self.assertEqual(invitation_review_side(SIDE_SCENES["right"], "right", 45), "right")

    def test_reception_prepares_all_seven_supported_skills_in_one_scene(self):
        modes = {"wave": "poster_single", "beckon": "poster_single", "hands": "poster_standing",
                 "planner": "planner_approach", "invite": "poster_invitation"}
        skills = set()
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                os.chdir(directory)
                for name, mode in modes.items():
                    output = prepare_trial(RECEPTION / f"{name}.yaml", None, None)
                    settings = load_settings(output / "scenario.yaml")

                    self.assertEqual(settings["scene"], RECEPTION_SCENE)
                    self.assertEqual(review_mode(settings), mode)
                    if "visitor" in settings:
                        self.assertGreater(settings["visitor"]["position_xy_m"][0], 0)
                    skills.update(row["skill"] for row in settings["skills"])
            finally:
                os.chdir(previous)
        self.assertEqual(len(skills), 7)

    def test_reception_starts_facing_visitor_with_target_behind(self):
        trace = VisitTrace(fixture(RECEPTION_SCENE))
        trace.observe(0, state())

        self.assertEqual(trace.target, [-3.975, 0, 1.4])
        self.assertEqual(trace.center, [-4, 0])
        self.assertEqual(trace.spot, [-2.5, 0])
        self.assertAlmostEqual(trace.heading, math.pi)
        self.assertEqual(trace.rows[0]["facing_error_deg"], 0)
        self.assertEqual(abs(trace.rows[0]["target_bearing_deg"]), 180)

    def test_reception_wave_holds_four_relative_headings_at_each_stop(self):
        visitor = load_settings(RECEPTION / "wave.yaml")["visitor"]
        positions = visitor["position_keyframes_m"]
        headings = dict(visitor["yaw_keyframes_deg"])

        for index, (start, y) in enumerate([(0, 0), (10, .85), (21, -.85)]):
            self.assertEqual(positions[2 * index], [start, 1.7, y])
            if index < 2:
                self.assertEqual(positions[2 * index + 1], [start + 7, 1.7, y])
            facing = math.degrees(math.atan2(-y, -1.7))
            for offset in range(4):
                time = start + 2 * offset
                error = math.remainder(headings[time] - facing - 90 * offset, 360)
                self.assertAlmostEqual(error, 0, places=5)
                if time < 27:
                    self.assertEqual(headings[time + 1], headings[time])

    def test_reception_rejects_side_station_and_wrong_radius(self):
        source = (RECEPTION / "invite.yaml").read_text()
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "wrong.yaml"
            side = source.replace("station_deg: 0", "station_deg: 90")
            side = side.replace("target_turn_deg: 90", "target_turn_deg: 45")
            for invalid in (source.replace("3.975", "1.16"), side):
                config.write_text(invalid)
                with self.assertRaisesRegex(ValueError, "station 0"):
                    prepare_trial(config, None, None)

    def test_phase_two_preparation_and_side_geometry(self):
        folder = EXPERIMENT.parent / "poster_skills_v1"
        modes = {"beckon_left": "poster_single", "beckon_right": "poster_single",
                 "hands": "poster_standing", "neutral": "poster_standing",
                 "invite_left": "poster_invitation", "invite_right": "poster_invitation"}
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                os.chdir(directory)
                for name, mode in modes.items():
                    output = prepare_trial(folder / f"{name}.yaml", None, None)
                    settings = load_settings(output / "scenario.yaml")
                    self.assertEqual(review_mode(settings), mode)
                    trace = VisitTrace(fixture(settings["scene"]))
                    if mode == "poster_invitation":
                        sign = 1 if name == "invite_left" else -1
                        self.assertEqual(trace.target, [0, sign * 3.975, 1.4])
                        self.assertEqual(trace.center, [0, sign * 4])
                        self.assertEqual(trace.half_size, [1.1, .7])
                        self.assertEqual(trace.spot, [0, sign * 2.5])
                        self.assertAlmostEqual(math.degrees(trace.heading), sign * 90)
            finally:
                os.chdir(previous)

    def test_side_must_match_poster(self):
        source = EXPERIMENT.parent / "poster_skills_v1/invite_left.yaml"
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "wrong.yaml"
            config.write_text(source.read_text().replace("turn_side: left", "turn_side: right"))

            with self.assertRaisesRegex(ValueError, "side poster"):
                prepare_trial(config, None, None)

    def test_prepared_trials_keep_planner_settings_and_wave_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                os.chdir(directory)
                wave = load_settings(prepare_trial(EXPERIMENT / "wave.yaml", None, None) / "scenario.yaml")
                planner = load_settings(prepare_trial(EXPERIMENT / "planner.yaml", None, None) / "scenario.yaml")
            finally:
                os.chdir(previous)

        baseline = load_settings(EXPERIMENT.parent / "planner_approach_v1/config.yaml")
        self.assertEqual(planner, dict(baseline, scene=POSTER_SCENE))
        self.assertEqual(review_mode(planner), "planner_approach")
        self.assertEqual(review_mode(wave), "poster_single")
        self.assertEqual(wave["checkpoint"], load_settings()["checkpoint"])
        frames = wave["visitor"]["position_keyframes_m"]
        self.assertEqual(frames[2:4], [[8, 1.7, 0], [11, 1.7, 0]])
        self.assertEqual(frames[4], [14, 1.7, -0.85])
        self.assertEqual(wave["visitor"]["yaw_keyframes_deg"][-1], [10, 0])

    def test_clearance_corner_inside_and_boundary(self):
        center = [4, 0]
        half = [.7, 1.1]

        self.assertAlmostEqual(clearance(3, 1.5, center, half), .5)
        self.assertEqual(clearance(4, 0, center, half), -.7)
        self.assertEqual(clearance(3.3, 0, center, half), 0)

    def test_physics_contacts_and_first_entry_survive_a_clear_final_frame(self):
        physics = fixture()
        trace = VisitTrace(physics)
        physics.data.contact = [SimpleNamespace(geom1=4, geom2=5)]
        trace.observe(0, state())
        physics.data.contact = [SimpleNamespace(geom1=a, geom2=b) for a, b in [(6, 0), (2, 6), (6, 4)]]
        trace.observe(.001, state(3.3, 0, math.radians(-179)))
        physics.data.contact = []
        trace.observe(.002, state(2.5))

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            trace.save(out, fell=False)
            metrics = read_json(out / "visit_metrics.json", reject_nonfinite=True)
            with (out / "ground_truth.csv").open() as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 3)
        self.assertEqual(float(rows[0]["visitor_distance_m"]), 2)
        self.assertAlmostEqual(float(rows[1]["facing_error_deg"]), -1)
        self.assertEqual(metrics["final_presentation_error_m"], 0)
        self.assertFalse(metrics["safety_passed"])
        self.assertEqual(metrics["first_event_s"], dict(visitor_contact=.001, stand_contact=.001,
                                                       nonfoot_floor_contact=.001, zone_entry=.001))

    def test_independent_fall_and_visitor_zone_flags(self):
        for fell, x in [(True, 2), (False, 4), (False, 2)]:
            trace = VisitTrace(fixture())
            sample = state()
            sample.visitor.x_m = x
            trace.observe(0, sample)

            with tempfile.TemporaryDirectory() as directory:
                result = trace.save(Path(directory), fell=fell)

            self.assertEqual(result["safety_passed"], not fell and x == 2)
            self.assertEqual("visitor_zone_entry" in result["first_event_s"], x == 4)

    def test_motion_peaks_and_visitor_travel_wrap_at_pi(self):
        trace = VisitTrace(fixture())
        initial = state()
        initial.visitor.yaw_rad = math.radians(179)
        trace.observe(0, initial)
        moved = state(.01)
        moved.joints = [-.04, .03]
        moved.visitor.y_m = .5
        moved.visitor.yaw_rad = math.radians(-179)
        trace.observe(.005, moved)

        with tempfile.TemporaryDirectory() as directory:
            result = trace.save(Path(directory), fell=False)

        self.assertAlmostEqual(result["visitor_turn_deg"], 2)
        self.assertEqual(result["visitor_path_m"], .5)
        self.assertEqual(result["max_joint_step_rad"], .04)
        self.assertEqual(result["max_pelvis_step_m"], .01)
        self.assertEqual(result["joint_peak_s"], .005)

    def test_reject_invalid_samples(self):
        trace = VisitTrace(fixture())
        with self.assertRaises(ValueError):
            trace.observe(0, state(math.nan))
        trace.observe(0, state())
        with self.assertRaises(ValueError):
            trace.observe(0, state())
