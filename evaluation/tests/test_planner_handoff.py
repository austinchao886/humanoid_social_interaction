"""Check handoff state and observed source evidence without simulation."""

from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from common.scripts.json_files import read_json
from evaluation.scripts.planner_handoff import RoundTrip, confirmed_transitions, score_wave, settled


def sample(t, distance=.9):
    return {
        "time_s": t,
        "physics_time_s": 4.0 + t,
        "distance_m": distance,
        "pelvis_speed_m_s": .02,
        "both_feet_supported": True,
        "right_wrist_side_m": .12 * math.sin(2 * math.pi * t),
        "right_wrist_height_m": 0.02,
    }


class HandoffTests(unittest.TestCase):
    def test_return_waits_for_two_seconds_and_reuses_tracker(self):
        physics, tracker, policy = Mock(), Mock(), Mock()
        policy.warmup_ticks = 0
        trial = RoundTrip(physics, tracker, policy, Mock())
        trial.stand_start = 0
        trial.dwell_start = 4
        advance = Mock()

        self.assertTrue(trial.control(sample(2, 2), Mock(), advance))
        self.assertTrue(trial.control(sample(5.98), Mock(), advance))
        tracker.enable_streaming.assert_not_called()
        self.assertFalse(trial.control(sample(6), Mock(), advance))

        tracker.request_planner.assert_called_once()
        tracker.enable_streaming.assert_called_once_with(advance)
        tracker.send_reference.assert_called_once()
        self.assertEqual(trial.skill(8.1), "wave_greet")
        trial.recovery_start = 15.6
        self.assertFalse(trial.finished(16.0))
        self.assertTrue(trial.finished(16.1))
        self.assertFalse(settled({**sample(3), "both_feet_supported": False}))

    def test_source_changes_are_not_created_by_requests(self):
        native = [{"index": "4", "motion_name": "streamed"}, {"index": "6", "motion_name": "planner_motion"}]
        rows = confirmed_transitions(native, [(4, 0), (5, 1), (6, 2)], [sample(1), sample(2), sample(3)])

        self.assertEqual([r["source"] for r in rows], ["streamed", None, "planner_motion"])
        self.assertEqual(rows[2]["observed_s"], 3)
        self.assertEqual(rows[2]["native_index"], 6)
        self.assertEqual(rows[2]["distance_m"], .9)

    def test_coverage_rejects_missing_controller_indices(self):
        trial = RoundTrip(Mock(), Mock(), Mock(), Mock())
        trial.samples = [sample(i / 50) for i in range(101)]
        trial.arrivals = [(i, i) for i in range(101)]
        transitions = [{"observed_s": 0, "source": "planner_motion"}]

        def source_at(time_s):
            return "planner_motion"

        self.assertTrue(trial.source_covers(transitions, .1, 1.9, "planner_motion", source_at))
        trial.arrivals.remove((40, 40))
        self.assertFalse(trial.source_covers(transitions, .1, 1.9, "planner_motion", source_at))

    @unittest.skipUnless(all(find_spec(name) for name in ("numpy", "scipy", "matplotlib")),
                         "Requires the simulation scoring dependencies")
    def test_wave_scores_measured_repeated_sweep(self):
        measured = [sample(i / 200) for i in range(1200)]

        metrics = score_wave(measured)

        self.assertGreaterEqual(metrics["complete_cycles"], 1)
        self.assertEqual(metrics["raised_fraction"], 1.0)

    @patch("evaluation.scripts.planner_handoff.score_wave",
           return_value={"complete_cycles": 3, "raised_fraction": .8})
    def test_report_requires_both_native_labels_and_measured_wave(self, score):
        trial = RoundTrip(Mock(), Mock(), Mock(), Mock())
        trial.stand_start, trial.planner_s, trial.dwell_start, trial.return_s = .1, 2.1, 5.0, 7.0
        trial.return_enabled = True
        trial.requests = {"planner": 2.1, "stream": 7.0}
        trial.samples = [sample(i / 50, 2.0 if i < 150 else .9) for i in range(851)]
        trial.arrivals = [(i, i) for i in range(851)]
        labels = ["streamed" if i < 106 or i >= 352 else "planner_motion" for i in range(851)]

        with TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "controller").mkdir()
            path = out / "controller/motion_name.csv"
            path.write_text("index,motion_name\n" + "".join(f"{i},{label}\n" for i, label in enumerate(labels)))
            result = trial.report(out, {"failures": []})

            self.assertTrue(result["passed"])
            self.assertEqual(result["switches"]["to_planner"]["native_index"], 106)
            self.assertEqual(result["switches"]["to_stream"]["observed_s"], 7.04)
            self.assertGreaterEqual(result["wave"]["complete_cycles"], 1)
            self.assertEqual(score.call_args.args[0][0]["time_s"], 9.0)
            self.assertEqual(read_json(out / "handoff_metrics.json"), result)
            self.assertTrue((out / "native_receipts.csv").read_text().startswith("native_index,"))
            trial.arrivals.remove((300, 300))
            incomplete = trial.report(out, {"failures": []})
            self.assertIn("continuous_planner_source_not_confirmed", incomplete["failures"])
