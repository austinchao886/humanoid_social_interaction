"""Exercise named scenarios, older inline settings, and exact legacy turn timing."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from evaluation.scripts.scenarios import ROOT, load_settings, prepare_trial, review_mode, visitor_position_keyframes


class ScenarioTests(unittest.TestCase):
    def test_config_default_can_be_overridden(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_text("default_scenario: front\ncheckpoint: test.pt\n")
            self.assertEqual(load_settings(path)["scenario"], "front")
            override = load_settings(path, scenario="wave_left")
            self.assertEqual(override["scenario"], "wave_left")
            self.assertEqual(override["checkpoint"], "test.pt")

    def test_current_and_historical_turn_have_distinct_timelines(self):
        current = load_settings(scenario="turn_in_place")
        legacy = load_settings(scenario="turn_in_place_legacy")
        self.assertEqual(current["scenario"], "turn_in_place")
        self.assertEqual(current["visitor"]["yaw_keyframes_deg"], [[0, 180], [6, 180], [8, 0], [18, 0], [20, 180]])
        self.assertEqual(legacy["visitor"]["yaw_keyframes_deg"][1:4], [[4.98, 180], [5.98, 90], [7.98, 90]])
        self.assertEqual(current["skills"], legacy["skills"])

    def test_side_cases_keep_the_original_single_skill(self):
        for name, skill in (("wave", "wave_greet"), ("beckon", "beckon")):
            for side, y in (("left", 0.85), ("right", -0.85)):
                with self.subTest(skill=skill, side=side):
                    settings = load_settings(scenario=f"{name}_{side}")
                    self.assertEqual(settings["duration_s"], 16)
                    self.assertEqual(settings["skills"], [{"time_s": 0, "skill": skill}])
                    self.assertEqual(settings["visitor"]["position_xy_m"], [1.7, y])

    def test_inline_settings_can_be_replayed(self):
        settings = load_settings(scenario="front")
        settings.pop("scenario")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.yaml"
            path.write_text(yaml.safe_dump(settings))
            self.assertEqual(load_settings(path), settings)

    def test_position_keyframes_preserve_fixed_start_and_validate_timeline(self):
        visitor = {"position_xy_m": [1, 2]}
        self.assertEqual(visitor_position_keyframes(visitor, 5), [[0, 1, 2]])
        frames = [[0, 1, 2], [3, 0, 2]]
        visitor["position_keyframes_m"] = frames
        self.assertEqual(visitor_position_keyframes(visitor, 5), frames)
        for invalid in ([], [[0, 0, 0]], [[0, 1, 2], [6, 0, 2]], [[0, 1, float("nan")]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                visitor_position_keyframes({**visitor, "position_keyframes_m": invalid}, 5)

    def test_goodbye_works_with_both_policy_routes_and_keeps_its_id(self):
        configs = ROOT / "evaluation/experiments/wave_goodbye_v1"
        with tempfile.TemporaryDirectory() as folder:
            previous = os.getcwd()
            try:
                os.chdir(folder)
                for name in ("straight", "left", "right", "turn", "single"):
                    trial = prepare_trial(configs / f"{name}.yaml", None, None)
                    settings = load_settings(trial / "scenario.yaml")
                    skills = [entry["skill"] for entry in settings["skills"]]
                    if name == "single":
                        self.assertEqual(review_mode(settings), "poster_single")
                        self.assertEqual(skills, ["wave_goodbye"])
                    else:
                        self.assertEqual(review_mode(settings), "poster_standing")
                        self.assertEqual(skills, ["wait_neutral", "wave_goodbye", "wait_neutral"])
            finally:
                os.chdir(previous)

    def test_invitation_accepts_turn_side_for_a_shared_rear_scene(self):
        configs = ROOT / "evaluation/experiments/invite_rear_90_v1"
        with tempfile.TemporaryDirectory() as folder:
            previous = os.getcwd()
            try:
                os.chdir(folder)
                for side in ("right", "left"):
                    trial = prepare_trial(configs / f"{side}.yaml", None, None)
                    settings = load_settings(trial / "scenario.yaml")
                    self.assertEqual(settings["turn_side"], side)
                    self.assertEqual(settings["scene"], "evaluation/experiments/invite_rear_90_v1/rear.xml")
                settings["turn_side"] = "rear"
                invalid = Path("invalid.yaml")
                invalid.write_text(yaml.safe_dump(settings))
                with self.assertRaisesRegex(ValueError, "turn side"):
                    prepare_trial(invalid, None, None)
            finally:
                os.chdir(previous)

    def test_other_single_skill_demonstration_uses_generic_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference = root / "neutral.npz"
            with np.load(ROOT / "evaluation/experiments/invite_rear_90_v1/left.npz") as source:
                names = source["joint_names"]
                pose = source["reference_joint_pos_rad"][0]
            np.savez(reference, skill_id="wait_neutral", time_s=[0., .02], joint_names=names,
                     reference_joint_pos_rad=np.stack([pose, pose]), reference_joint_vel_rad_s=np.zeros((2, len(names))),
                     reference_root_quat_wxyz=np.tile([1., 0., 0., 0.], (2, 1)))
            settings = dict(demonstration_reference=str(reference), scene="execution_backend/sim/scenes/g1_visitor.xml",
                            skills=[{"time_s": 0, "skill": "wait_neutral"}], duration_s=.04,
                            visitor={"position_xy_m": [1., 0.], "yaw_keyframes_deg": [[0, 180]]})
            config = root / "neutral.yaml"
            config.write_text(yaml.safe_dump(settings))
            previous = Path.cwd()
            try:
                os.chdir(root)
                out = prepare_trial(config, None, None)
                saved = load_settings(out / "scenario.yaml")
            finally:
                os.chdir(previous)
            self.assertEqual(settings, saved)
            self.assertEqual(review_mode(saved), "demonstration")

    def test_invitation_review_requires_side_and_footfalls(self):
        settings = load_settings(ROOT / "evaluation/experiments/invite_rear_90_v1/left.yaml")
        self.assertEqual(review_mode(settings), "invitation")
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "invitation.yaml"
            for missing in ("turn_side", "record_footfalls"):
                with self.subTest(missing=missing):
                    config.write_text(yaml.safe_dump({k: v for k, v in settings.items() if k != missing}))
                    with self.assertRaisesRegex(ValueError, "turn side and a footfall recording"):
                        prepare_trial(config, None, None)
    def test_checkpoint_invitation_uses_invitation_review(self):
        settings = {"invite_evaluation": {"station_deg": 0, "target_turn_deg": 90}, "standing_hand_policy": True,
                    "skills": [{"time_s": 0, "skill": "invite_to_exhibit"}]}
        self.assertEqual(review_mode(settings), "invitation")

    def test_invitation_scoring_rejects_demonstration_or_gesture_sources(self):
        case = load_settings(ROOT / "evaluation/experiments/invite_rear_90_v1/left.yaml")
        case["invite_evaluation"] = {"station_deg": 0, "target_turn_deg": 90}
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "case.yaml"
            config.write_text(yaml.safe_dump(case))
            with self.assertRaisesRegex(ValueError, "checkpoint-driven"):
                prepare_trial(config, None, None)
            case.pop("demonstration_reference")
            case["standing_hand_policy"] = True
            case["skills"] = [{"time_s": 0, "skill": "beckon"}]
            config.write_text(yaml.safe_dump(case))
            with self.assertRaisesRegex(ValueError, "single-skill invitation"):
                prepare_trial(config, None, None)

    def test_unknown_scenario_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown scenario"):
            load_settings(scenario="unknown")
