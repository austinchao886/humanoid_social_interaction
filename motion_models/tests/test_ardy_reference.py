import unittest

import numpy as np

from motion_models.scripts.ardy_reference import resample


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(time_s=np.array([0., .04]), joint_names=np.arange(29).astype(str),
                         joint_pos_rad=np.tile([[0.], [1.]], (1, 29)),
                         joint_vel_rad_s=np.ones((2, 29)),
                         root_pose_wxyz_m=np.array([[0, 0, 0, 1, 0, 0, 0],
                                                    [0, 0, 0, -.8, 0, 0, -.6]]))

    def test_shortest_arc_and_end_hold(self):
        ref = resample(self.data, "wave_greet")
        np.testing.assert_allclose(ref["time_s"], [0, .02, .04, .06])
        np.testing.assert_allclose(ref["reference_joint_pos_rad"][:, 0], [0, .5, 1, 1])
        np.testing.assert_allclose(ref["reference_joint_vel_rad_s"][:, 0], [1, 1, 1, 0])
        q = ref["reference_root_quat_wxyz"]
        np.testing.assert_allclose(q[1], np.sqrt([.9, 0, 0, .1]))
        np.testing.assert_allclose(q[-1], [.8, 0, 0, .6])

    def test_invalid_clip(self):
        for key in ("root_pose_wxyz_m", "joint_names", "time_s", "joint_vel_rad_s"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                resample(dict(self.data, **{key: np.zeros(2)}), "wave_greet")
