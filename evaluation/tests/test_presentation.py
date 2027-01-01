"""Offline checks for presentation station transforms and measured review."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import yaml

from common.scripts.config import read_yaml_config
from common.scripts.json_files import write_json
from evaluation.scripts import presentation_trials, review_presentation, scenarios


class PresentationTrialTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "cases"
        self.checkpoint = Path("mock.pt")
        (self.root / self.checkpoint).touch()
        for directory in ("execution_backend", "third_party"):
            (self.root / directory).symlink_to(scenarios.ROOT / directory, target_is_directory=True)
        for module in (presentation_trials, scenarios, review_presentation):
            replacement = patch.object(module, "ROOT", self.root)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        presentation_trials.prepare(self.output, self.checkpoint)

    def test_ten_unseen_geometries_are_bisected_and_checkpoint_only(self):
        configs = list(self.output.glob("*.yaml"))
        self.assertEqual(len(configs), 10)
        for path in configs:
            config = read_yaml_config(path)
            station = config["station"]
            self.assertNotIn(station["radius_m"], [1., 1.5, 2.])
            self.assertNotIn(station["angle_deg"], [30., 45., 60.])
            self.assertNotIn("demonstration_reference", config)
            self.assertEqual([c["skill"] for c in config["skills"]],
                             ["wait_neutral", "present_exhibit", "wait_neutral"])
            trial = scenarios.prepare_trial(path, None, None)
            self.assertEqual(config, read_yaml_config(trial / "scenario.yaml"))
            model = mujoco.MjModel.from_xml_path(str(self.root / config["scene"]))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            target = data.site("poster_target").xpos[:2]
            visitor = np.array(config["visitor"]["position_xy_m"])
            self.assertAlmostEqual(np.arctan2(*target[::-1]), -np.arctan2(*visitor[::-1]))
            self.assertEqual(bool(target[1] > 0), station["side"] == "left")
            yaw = np.radians(station["heading_deg"])
            rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            origin = np.array(station["origin_xy_m"])
            np.testing.assert_allclose(rotation @ target + origin, [-3.975, 0.], atol=1e-7)
            np.testing.assert_allclose(rotation @ visitor + origin, station["visitor_xy_m"], atol=1e-7)

    def test_invalid_station_and_incomplete_recording(self):
        with self.assertRaises(ValueError):
            presentation_trials.prepare_case(self.output, self.checkpoint, "point", "back")
        path = self.output / "right_show.yaml"
        settings = read_yaml_config(path)
        path.write_text(yaml.safe_dump(dict(settings, record_footfalls=False)))
        with self.assertRaisesRegex(ValueError, "record_footfalls"):
            scenarios.prepare_trial(path, None, None)
        write_json(self.output / "trial.json", dict(settings=settings))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            review_presentation.review(self.output)
        np.savez(self.output / "footfall_trace.npz", time_s=[0.], qpos=np.zeros((1, 50)),
                 visitor_xy_yaw=np.zeros((1, 3)))
        with self.assertRaisesRegex(ValueError, "Incomplete physics"):
            review_presentation.physics_metrics(self.output, settings)

    def test_horizontal_only_error_and_degenerate_forearm(self):
        elbow = np.zeros(3)
        wrist = np.array([1., 0., .5])
        error = review_presentation.horizontal_error
        self.assertAlmostEqual(error(elbow, wrist, np.array([1., -1., 1.4])), 45.)
        self.assertAlmostEqual(error(elbow, wrist, np.array([-1., 0., 20.])), 180.)
        with self.assertRaises(ValueError):
            error(elbow, elbow, wrist)
