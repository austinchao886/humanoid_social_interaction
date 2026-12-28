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
