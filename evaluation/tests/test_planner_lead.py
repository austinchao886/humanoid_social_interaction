"""Synthetic single-aisle interactions, without MuJoCo assets or a learned checkpoint."""
from math import atan2, degrees
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.scripts.planner_lead import ExhibitSequence, Lead, native_modes, validate_lead
from evaluation.scripts.scenarios import ROOT, load_settings, review_mode, validate_visitor


EXPERIMENT = ROOT / "evaluation/experiments/lead_exhibit_preview_v1"


class TestSequence(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(EXPERIMENT.parent / "exhibit_sequence_v1/steady.yaml")
        self.sequence = ExhibitSequence(self.settings["planner_lead"], (-2.66, 1.74), -1.57, 0.)

    def test_configs_and_event_required(self):
        for key in ("steady", "direct", "beckon"):
            settings = load_settings(EXPERIMENT.parent / f"exhibit_sequence_v1/{key}.yaml")
            validate_lead(settings)
            validate_visitor(settings["visitor"], settings["duration_s"])
            self.assertTrue((ROOT / settings["scene"]).is_file())
        for override in ({"exhibit_sequence": True}, {"duration_s": 15}, {"planner_lead": None},
                         {"skills": self.settings["skills"][:-1] + [{"time_s": 20, "skill": "present_exhibit"}]}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_lead(dict(self.settings, **override))

    def drive(self, t, x=-2.65, visitor=-1.5):
        return self.sequence.update(t, (x, 1.73), (visitor, 0.), 1.5)

    def test_arrival_needs_continuous_support_position_speed_and_heading(self):
        self.assertIsNone(self.drive(0., 0., .95))
        self.assertIsNone(self.drive(5.6, 0., .95))
        self.assertEqual(self.drive(7., 0., .95)[0], 0)
        self.assertEqual(self.drive(8.5, 0., .95)[0], 1)
        self.drive(18.)
        self.assertEqual(self.sequence.phase, "arrive")
        for i, values in enumerate(((.31, 0, 0, True), (.1, 23, 0, True),
                                    (.1, 0, .15, True), (.1, 0, 0, False))):
            self.sequence.observe(19 + i, .1, 0, 0, True)
            self.sequence.observe(19.3 + i, *values)
            self.assertEqual(self.drive(19.5 + i)[0], 0)
        self.sequence.observe(24., .1, 0, .01, True)
        self.assertIsNone(self.drive(24.5))
        self.assertEqual(self.sequence.phase, "settle")
        self.sequence.warming = True
        self.drive(25.5)
        self.assertEqual(self.sequence.phase, "settle")
        self.sequence.warming = False
        self.drive(28.)
        self.assertEqual(self.sequence.phase, "present")
        self.drive(44.)
        self.assertEqual(self.sequence.phase, "finish")

    def test_new_aisle_looks_back_on_negative_x(self):
        self.drive(5.6, 0., .95)
        self.drive(7., 0., .95)
        self.drive(8.5, 0., .95)
        self.assertEqual(self.drive(11., -1.3, .45)[0], 0)
        self.assertEqual(self.sequence.phase, "stop")


class TestLead(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(EXPERIMENT / "steady.yaml")
        self.lead = Lead(self.settings["planner_lead"], (1.5, 2.7), 3.14, 0.)

    def test_preview_scenarios(self):
        for name in ("steady", "pause", "beckon"):
            settings = load_settings(EXPERIMENT / f"{name}.yaml")
            validate_lead(settings)
            validate_visitor(settings["visitor"], settings["duration_s"])
            self.assertEqual(review_mode(settings), "capture")
            self.assertTrue((ROOT / settings["scene"]).is_file())

    def test_invalid_or_conflicting_inputs(self):
        for override in ({"planner_handoff": True}, {"skills": []}, {"capture_only": False},
                         {"checkpoint": "motion_models/outputs/../outside.pt"},
                         {"planner_lead": dict(self.settings["planner_lead"], resume_gap_m=1.6)}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_lead(dict(self.settings, **override))

    def drive(self, time, visitor_y, xy=(0.6, 1.2)):
        return self.lead.update(time, xy, (0., visitor_y), 0.)

    def test_lateral_separation_and_station(self):
        self.drive(0, -.95, (0., 0.))
        fast = self.drive(1.4, .2, (1.4, 1.2))
        self.assertEqual(fast[0], 1)
        slow = self.drive(2., -.29, (1.4, 1.2))
        self.assertLess(slow[-1], fast[-1])
        self.assertGreater(slow[-1], 0.)
        self.assertEqual(self.drive(5., 1.5, (1.45, 2.7))[0], 0)
        self.assertEqual(self.lead.phase, "arrive")

    def stop_and_turn(self):
        self.drive(1.4, 0.)
        self.assertEqual(self.drive(2., -.45)[0], 0)
        self.assertEqual(self.lead.phase, "stop")
        start = self.lead.yaw
        self.drive(2.8, -.45)
        _, _, facing, speed = self.drive(5.1, -.45)
        self.assertEqual(speed, 0.)
        self.assertAlmostEqual(degrees(start - atan2(facing[1], facing[0])), 115.)

    def test_closing_gap_suppresses_beckon_until_caught_up(self):
        self.stop_and_turn()
        self.drive(6.1, -.2)
        self.assertEqual(self.lead.phase, "look_back")
        self.drive(6.6, .2)
        self.assertEqual(self.lead.phase, "resume")
        self.assertEqual(self.drive(8.1, .2)[0], 1)

    def test_still_behind_beckons_once_then_waits(self):
        self.stop_and_turn()
        for t in (6.1, 7.4, 12.3, 17.4):
            self.assertEqual(self.drive(t, -.45)[0], 0)
        self.drive(18.1, .15)
        self.assertEqual(self.drive(20., .15)[0], 1)
        self.assertEqual([e["phase"] for e in self.lead.events],
                         ["walk", "stop", "look_back", "prepare", "beckon", "recover", "resume", "walk"])

    def test_cancel_if_visitor_moves_during_preparation(self):
        self.stop_and_turn()
        self.drive(6.1, -.45)
        self.drive(7.4, -.2)
        self.assertEqual(self.lead.phase, "recover")

    def test_native_mode_order(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "controller"
            path.mkdir()
            (path / "motion_name.csv").write_text(
                "motion_name\nplanner_motion\nstreamed\nstreamed\nplanner_motion\n")
            self.assertEqual(native_modes(Path(d)), ["planner_motion", "streamed", "planner_motion"])
