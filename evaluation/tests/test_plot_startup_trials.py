import tempfile
import unittest
from pathlib import Path

import numpy as np

from common.scripts.json_files import write_json
from evaluation.scripts.plot_startup_trials import plot_trials


class StartupPlotTests(unittest.TestCase):
    def test_plot_accepts_a_switched_trial_without_any_forward_landing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = [root / "standing", root / "switched"]
            t = np.arange(1200) / 200
            for case, start in zip(cases, [0, 2]):
                case.mkdir()
                write_json(case / "wrist_scores.json", {"segments": [
                    {"skill": "approach_visitor", "window_s": [start, start + 2], "footfalls": {"events": []}}]})
                skills = np.where((t >= start) & (t < start + 2), "approach_visitor", "wave_greet")
                np.savez(case / "footfall_trace.npz", time_s=t, accepted_skill=skills,
                         visitor_xy_yaw=np.tile([2, 0, 0], (len(t), 1)), qpos=np.zeros((len(t), 7)),
                         contact=np.zeros(len(t), bool), torso_yaw=np.zeros(len(t)))
            output = root / "curve.png"
            plot_trials(*cases, output)
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG"))

