"""Exercise named scenarios, older inline settings, and exact legacy turn timing."""
from pathlib import Path
import tempfile
import unittest

import yaml

from evaluation.scripts.scenarios import load_settings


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

    def test_unknown_scenario_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown scenario"):
            load_settings(scenario="unknown")
