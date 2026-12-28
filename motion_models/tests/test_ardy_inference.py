import unittest

import numpy as np

from motion_models.scripts.ardy_inference import trajectory


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.qpos = np.zeros((4, 36))
        self.qpos[:, 3] = 1
        self.names = [str(i) for i in range(29)]
        self.times = np.arange(4) / 25

    def test_named_trajectory(self):
        self.qpos[:, 7] = 2 * self.times
        result = trajectory(self.qpos, self.names, self.times)
        self.assertEqual(result["root_pose_wxyz_m"].shape, (4, 7))
        np.testing.assert_equal(result["joint_names"], self.names)
        np.testing.assert_allclose(result["joint_pos_rad"], self.qpos[:, 7:])
        np.testing.assert_allclose(result["joint_vel_rad_s"][:, 0], 2)

    def test_invalid_poses(self):
        with self.assertRaises(ValueError):
            trajectory(self.qpos, ["x"] * 29, self.times)
        self.qpos[0, 3] = 0
        with self.assertRaises(ValueError):
            trajectory(self.qpos, self.names, self.times)


class CaseTests(unittest.TestCase):
    def test_free_and_constrained_exports(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from motion_models.scripts.ardy_inference import run_case

        settings = dict(duration_s=1, prompt="wave", checkpoint="G1", seed=42)
        with TemporaryDirectory() as directory, patch(
            "motion_models.scripts.ardy_inference.generate", return_value=({"joint_pos_rad": np.zeros((25, 29))}, None)
        ) as generate, patch("subprocess.check_output", return_value="upstream"):
            out = Path(directory)
            run_case(None, settings, out / "free")
            self.assertIsNone(generate.call_args.args[-1])
            self.assertFalse((out / "free/constraints.json").exists())
            settings["fixed_root_heading"] = [[0, 0], [1, 0]]
            run_case(None, settings, out / "fixed")
            np.testing.assert_array_equal(generate.call_args.args[-1], np.zeros(25))
            self.assertTrue((out / "fixed/constraints.json").is_file())
            with self.assertRaises(FileExistsError):
                run_case(None, settings, out / "fixed")
            with self.assertRaises(ValueError):
                run_case(None, dict(settings, prompt=""), out / "invalid")
