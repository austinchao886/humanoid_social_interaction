"""Verify checkpoint-only invitation settings and their actual MuJoCo scene geometry."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import yaml

from common.scripts.config import read_yaml_config
from evaluation.scripts import invite_direction_trials, scenarios
from evaluation.scripts.invite_semicircle import geometry


class InviteDirectionTrialTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "cases"
        self.checkpoint = Path("candidate/checkpoint.pt")
        (self.root / self.checkpoint).parent.mkdir()
        (self.root / self.checkpoint).touch()  # Scenario preparation only checks the path.
        for module in (invite_direction_trials, scenarios):
            replacement = patch.object(module, "ROOT", self.root)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        invite_direction_trials.prepare(self.output, self.checkpoint)

    def test_sweep_settings_scene_positions_and_prepared_trials(self):
        stations = ((45., 1.16), (22.5, 1.16), (52.5, 1.16), (22.5, .85), (22.5, 1.60))
        cases = list(self.output.glob("*.yaml"))
        self.assertEqual(len(cases), len(stations) * 2)
        for side in ("left", "right"):
            for angle, radius in stations:
                with self.subTest(angle=angle, radius=radius, side=side):
                    path = self.output / f"{side}_{round(angle * 10)}_{round(radius * 100)}.yaml"
                    settings = read_yaml_config(path)
                    start, target = geometry(angle, side, radius)
                    self.assertEqual(settings["invite_evaluation"],
                                     dict(station_deg=angle, radius_m=radius, target_turn_deg=target))
                    self.assertIs(settings["standing_hand_policy"], True)
                    self.assertIs(settings["record_footfalls"], True)
                    self.assertEqual(settings["turn_side"], side)
                    self.assertEqual(settings["skills"], [{"time_s": 0, "skill": "invite_to_exhibit"}])
                    self.assertEqual(settings["checkpoint"], str(self.checkpoint))
                    self.assertNotIn("demonstration_reference", settings)
                    trial = scenarios.prepare_trial(path, None, self.checkpoint)
                    self.assertEqual(read_yaml_config(trial / "scenario.yaml"), settings)

                    model = mujoco.MjModel.from_xml_path(str(self.root / settings["scene"]))
                    pose = mujoco.MjData(model)
                    mujoco.mj_forward(model, pose)
                    pelvis = pose.body("pelvis").xpos[:2]
                    exhibit = pose.body("invite_exhibit").xpos[:2]
                    np.testing.assert_allclose(pelvis, [0., 0.], atol=1e-8)
                    np.testing.assert_allclose(pelvis - exhibit, start, atol=1e-8)
                    self.assertAlmostEqual(np.linalg.norm(pelvis - exhibit), radius)
                    signed = np.rad2deg(np.arctan2(exhibit[1] - pelvis[1], exhibit[0] - pelvis[0]))
                    self.assertAlmostEqual(signed, (1 if side == "left" else -1) * 2 * target)

    def test_invalid_geometry_fails_in_generation_and_scenario_validation(self):
        settings = read_yaml_config(self.output / "left_225_116.yaml")
        config = self.root / "invalid.yaml"
        for angle, side, radius in ((-1, "left", 1.), (91, "right", 1.), (45, "rear", 1.), (45, "left", 0.)):
            with self.subTest(angle=angle, side=side, radius=radius):
                with self.assertRaisesRegex(ValueError, "Invalid semicircle geometry"):
                    geometry(angle, side, radius)
                case = dict(settings["invite_evaluation"], station_deg=angle, radius_m=radius)
                config.write_text(yaml.safe_dump(dict(settings, invite_evaluation=case, turn_side=side)))
                with self.assertRaisesRegex(ValueError, "Invalid semicircle geometry"):
                    scenarios.prepare_trial(config, None, self.checkpoint)
