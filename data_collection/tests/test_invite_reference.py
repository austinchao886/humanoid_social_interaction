"""Exercise invitation composition with a synthetic 50 Hz turn and the local G1 scene."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from common.scripts.workspace import WORKSPACE_ROOT
from data_collection.scripts.common.robot import G1_JOINT_NAMES
from data_collection.scripts.invite_reference import compose, mirrored_channels, smooth_step


SCENE = WORKSPACE_ROOT / "evaluation/experiments/invite_rear_90_v1/rear.xml"


def make_synthetic_episode(root):
    # A separate, small pelvis rotation leaves the rest of the torso turn to the waist.
    count = 92
    yaw = np.interp(np.arange(count), [10, 80], [0., -20.5])
    quats = np.roll(Rotation.from_euler("z", yaw, degrees=True).as_quat(), 1, axis=1)
    joints = np.zeros((count, len(G1_JOINT_NAMES)))
    for side in ("left", "right"):
        for joint, value in (("knee", .35), ("hip_pitch", -.18), ("ankle_pitch", -.17), ("elbow", .35)):
            joints[:, G1_JOINT_NAMES.index(f"{side}_{joint}_joint")] = value
    episodes = root / "episodes"
    episodes.mkdir()
    np.savez(episodes / "turn.npz", joint_names=G1_JOINT_NAMES, measured_joint_pos_rad=joints,
             measured_root_quat_wxyz=quats, measured_root_position_m=np.tile([0., 0., .78], (count, 1)))


class InviteReferenceTests(unittest.TestCase):
    def test_smooth_step_clamps_and_increases_between_endpoints(self):
        ramp = smooth_step(np.linspace(-1, 3, 41), 0, 2)
        np.testing.assert_array_equal(ramp[:11], 0.)
        self.assertTrue(np.all(np.diff(ramp[10:31]) > 0))
        np.testing.assert_array_equal(ramp[30:], 1.)

    def test_mirror_exchanges_sides_and_reflects_roll_and_yaw(self):
        names = ["left_hip_pitch_joint", "waist_yaw_joint", "right_hip_roll_joint", "left_hip_roll_joint",
                 "waist_pitch_joint", "right_hip_pitch_joint", "right_wrist_yaw_joint", "left_wrist_yaw_joint"]
        values = np.array([[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]])
        expected = [[6, -2, -4, -3, 5, 1, -8, -7], [14, -10, -12, -11, 13, 9, -16, -15]]
        mirrored = mirrored_channels(values, names)
        np.testing.assert_array_equal(mirrored, expected)
        np.testing.assert_array_equal(mirrored_channels(mirrored, names), values)

    def test_composed_trajectory_and_signed_turns(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            make_synthetic_episode(root)
            for side, sign in (("left", 1), ("right", -1)):
                final_yaw = {}
                for turn in (45, 67.5, 90):
                    with self.subTest(side=side, turn=turn):
                        output = root / f"{side}_{turn}.npz"
                        compose(root, SCENE, side, output, turn, source_episode="turn", first_frame=0)
                        with np.load(output, allow_pickle=False) as reference:
                            self.assertEqual(reference["skill_id"].item(), "invite_to_exhibit")
                            self.assertEqual(reference["joint_names"].tolist(), G1_JOINT_NAMES)
                            times = reference["time_s"]
                            np.testing.assert_allclose(times, np.arange(350) / 50)
                            for channel in ("reference_joint_pos_rad", "reference_joint_vel_rad_s"):
                                values = reference[channel]
                                self.assertEqual(values.shape, (len(times), len(G1_JOINT_NAMES)))
                                self.assertTrue(np.isfinite(values).all())
                            quats = reference["reference_root_quat_wxyz"]
                            self.assertEqual(quats.shape, (len(times), 4))
                            self.assertTrue(np.isfinite(quats).all())
                            np.testing.assert_allclose(np.linalg.norm(quats, axis=1), 1., atol=1e-7)
                            final_yaw[turn] = Rotation.from_quat(np.roll(quats[-1], -1)).as_euler(
                                "xyz", degrees=True)[2]
                            self.assertGreater(sign * final_yaw[turn], 0)
                magnitudes = [sign * final_yaw[turn] for turn in (45, 67.5, 90)]
                self.assertLess(magnitudes[0], magnitudes[1])
                self.assertLess(magnitudes[1], magnitudes[2])
                # The stored pelvis reference includes different tracking trims on each side.
                self.assertAlmostEqual(magnitudes[2] / magnitudes[0], 2., delta=.12)

    def test_turn_outside_supported_interval_is_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for turn in (44, 91):
                with self.subTest(turn=turn), self.assertRaisesRegex(ValueError, "45–90 degrees"):
                    compose(root, SCENE, "right", root / "invalid.npz", turn)
