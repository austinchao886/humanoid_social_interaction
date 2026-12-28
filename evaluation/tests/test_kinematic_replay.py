import unittest

import numpy as np

from evaluation.scripts.kinematic_replay import score, validate, yaw


class ReplayTests(unittest.TestCase):
    def test_right_turn(self):
        rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(yaw(rotation), -90)
        times = np.arange(100) / 25
        target = np.maximum(-45, -30 * times)
        frames = dict(root_m=np.zeros((100, 3)), pelvis_deg=target, torso_deg=target,
                      right_wrist_torso_m=np.zeros((100, 3)), wrist_above_shoulder_m=np.zeros(100))
        frames["left_wrist_torso_m"] = np.zeros((100, 3))
        frames["left_wrist_torso_m"][:, 1] = -.1 * np.sin(2 * np.pi * times)
        frames["left_wrist_above_shoulder_m"] = np.full(100, -.2)
        result = score(times, frames, target)
        self.assertEqual(result["left_wave"]["complete_cycles"], 3)
        self.assertEqual(result["left_wave"]["raised_fraction"], 0)
        self.assertEqual(result["commanded_turn_left_wave"]["complete_cycles"], 1)
        self.assertEqual(result["wave"]["complete_cycles"], 0)
        self.assertEqual(result["pelvis_deg"]["change"], -45)
        self.assertEqual(result["torso_deg"]["final_error"], 0)
        self.assertEqual(result["commanded_turn_wave"]["complete_cycles"], 0)
        self.assertEqual(result["max_drift_m"], 0)

    def test_bad_timeline(self):
        data = dict(time_s=np.arange(3) / 25, joint_names=np.arange(29).astype(str),
                    root_pose_wxyz_m=np.tile([0, 0, .8, 1, 0, 0, 0], (3, 1)),
                    joint_pos_rad=np.zeros((3, 29)))
        validate(data)
        data["time_s"][1] = 0
        with self.assertRaises(ValueError):
            validate(data)
