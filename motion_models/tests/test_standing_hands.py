import unittest

import numpy as np
import torch

from motion_models.scripts.masked_inference import Reference
from motion_models.scripts.standing_hands import (
    HAND_SKILLS,
    INVITE,
    HandDecoder,
    StandingHandPolicy,
    exhibit_direction,
    features,
    visitor_local_xy,
)


class Gesture:
    masks = {"wave_greet": ["robot_state"], "wave_goodbye": ["robot_state"]}
    names = ["waist_yaw_joint"] + [f"joint_{i}" for i in range(28)]
    limits = np.tile([-2.0, 2.0], (29, 1))
    warmup_ticks = 175
    latest_observation = np.zeros(86)

    def __init__(self):
        self.tick = -1
        self.yaw = 0.2

    def warmup(self, tick, root, joints):
        return Reference(np.zeros(32), np.zeros(29), 0, None, None)

    def step(self, **state):
        self.tick += 1
        first = max(0, self.tick - 2)
        plan = np.full((self.tick + 61 - first, 32), 0.2) if self.tick % 10 == 0 else None
        if plan is not None:
            plan[:, 31] = self.yaw
        return Reference(np.full(32, 0.2), np.zeros(29), self.warmup_ticks + first, plan, None)


class StandingHandsTests(unittest.TestCase):
    def test_visitor_position_uses_measured_pelvis_heading(self):
        s = np.sqrt(0.5)
        local = visitor_local_xy(np.array([2, 3, 1, s, 0, 0, s]), [2, 4])
        np.testing.assert_allclose(local, [1, 0], atol=1.0e-6)

    def test_masked_checkpoint_ignores_xy_for_every_standing_skill(self):
        q = np.zeros(29)
        root = np.array([0., 0., 0.8, 1., 0., 0., 0.])
        spec = dict(version=2, mask_visitor_xy=True, mean=torch.zeros(158), scale=torch.ones(158),
                    output_mean=torch.zeros(32), output_scale=torch.ones(32), weights=HandDecoder(158).state_dict())
        for skill in HAND_SKILLS:
            plans = []
            for xy in ([0.8, 0.], [-1.6, 2.]):
                policy = StandingHandPolicy(Gesture(), spec, Gesture.names)
                self.assertNotIn("visitor_relative_xy", policy.masks[skill])
                policy.warmup(0, root, q)
                plans.append(policy.step(skill=skill, joints=q, joint_velocities=q,
                                         root_pose=root, visitor_xy=xy).future_pose)
            np.testing.assert_array_equal(plans[0], plans[1])

    def test_goodbye_keeps_the_wave_transition_into_neutral(self):
        spec = dict(version=2, mask_visitor_xy=True, mean=torch.zeros(158), scale=torch.ones(158),
                    output_mean=torch.zeros(32), output_scale=torch.ones(32), weights=HandDecoder(158).state_dict())
        root = np.array([0., 0., 0.8, np.cos(.3), 0., 0., np.sin(.3)])
        state = dict(joints=np.zeros(29), joint_velocities=np.zeros(29), root_pose=root, visitor_xy=[1., 1.])
        baseline, goodbye = [StandingHandPolicy(Gesture(), spec, Gesture.names) for _ in range(2)]
        for policy in (baseline, goodbye):
            policy.warmup(0, root, state["joints"])

        for tick in range(81):
            original = "wave_greet" if 10 <= tick < 50 else "wait_neutral"
            skill = "wave_goodbye" if 17 <= tick < 50 else original
            expected = baseline.step(skill=original, **state)
            actual = goodbye.step(skill=skill, **state)

            self.assertEqual(goodbye.active_skill, skill)
            self.assertEqual(goodbye.onset, baseline.onset)
            np.testing.assert_array_equal(actual.pose, expected.pose)
        self.assertTrue(goodbye.from_wave)
        self.assertAlmostEqual(goodbye.held_heading, .6)

    def test_standing_chain_keeps_measured_heading_across_wrap_and_releases_on_gesture(self):
        gesture = Gesture()
        gesture.yaw = np.deg2rad(179)
        q = np.zeros(29)
        root = np.array([0., 0., 0.8, 1., 0., 0., 0.])
        # Make decoder channels identifiable independently of the reference overrides.
        spec = dict(version=2, mask_visitor_xy=True, mean=torch.zeros(158), scale=torch.ones(158),
                    output_mean=torch.full((32,), 0.4), output_scale=torch.zeros(32),
                    weights=HandDecoder(158).state_dict())
        policy = StandingHandPolicy(gesture, spec, gesture.names)
        policy.warmup(0, root, q)
        skills = {0: "wave_greet", 13: "offer_handshake", 31: "retract_hand",
                  46: "wait_neutral", 65: "wave_greet", 135: "wait_neutral"}
        for tick in range(151):
            if tick in skills:
                skill = skills[tick]
            # Simulate measured drift after the first standing command.
            yaw_deg = -179 if tick == 13 else 132
            yaw = np.deg2rad(yaw_deg)
            root[[3, 6]] = [np.cos(yaw / 2), np.sin(yaw / 2)]
            q[0] = -0.17 if tick == 13 else 0.08
            if tick == 65:
                gesture.yaw = np.deg2rad(128)
            ref = policy.step(skill=skill, joints=q, joint_velocities=np.zeros(29),
                              root_pose=root, visitor_xy=[1., np.sin(tick)])

            if tick == 13:
                self.assertAlmostEqual(np.rad2deg(policy.anchor[2][31]), -2)
                self.assertIsNone(ref.future_pose)
            if 20 <= tick <= 60 and ref.future_pose is not None:
                yaw_error = np.angle(np.exp(1j * (ref.future_pose[:, 31] - np.pi)))
                self.assertLess(np.abs(np.rad2deg(yaw_error)).max(), 1.01)
                last = ref.future_pose[-1]
                np.testing.assert_allclose(last[1:31], 0.4)
                self.assertAlmostEqual(last[0], -0.17)
                self.assertAlmostEqual(np.rad2deg(yaw_error[-1]), 1., places=4)
            if tick == 130:
                self.assertAlmostEqual(np.rad2deg(ref.pose[31]), 128., places=4)
            if tick == 150:
                self.assertAlmostEqual(np.rad2deg(ref.future_pose[-1, 31]), 132., places=4)
                self.assertAlmostEqual(ref.future_pose[-1, 0], 0.08)

    def test_invitation_latches_only_the_local_direction_and_learns_the_turn(self):
        q = np.zeros(29)
        root = np.array([3., 4., .78, np.sqrt(.5), 0., 0., np.sqrt(.5)])
        spec = dict(version=3, skills=[*HAND_SKILLS, INVITE], mask_visitor_xy=True,
                    mean=torch.zeros(158), scale=torch.ones(158), output_mean=torch.full((32,), .4),
                    output_scale=torch.zeros(32), weights=HandDecoder(158).state_dict())
        with self.assertRaises(ValueError):
            exhibit_direction(root, root[:2])
        for offset, side in (([-1., -1.], "left"), ([1., -1.], "right"), ([0., -1.], "right")):
            inputs = []
            for radius, visitor in ((.85, [0., 0.]), (1.60, [10., -4.])):
                policy = StandingHandPolicy(Gesture(), spec, Gesture.names)
                captured = []
                policy.net.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
                policy.warmup(0, root, q)
                for tick in range(11):
                    exhibit = root[:2] + (np.asarray(offset) * radius if tick == 0 else np.array([4., 0.]))
                    ref = policy.step(skill=INVITE, exhibit_xy=exhibit, root_pose=root,
                                      joints=q, joint_velocities=q, visitor_xy=visitor)
                self.assertEqual(policy.invite_side, side)
                self.assertEqual(captured[0].shape[-1], 158)
                np.testing.assert_array_equal(captured[0][:, 156:], 0.)
                np.testing.assert_allclose(captured[0][0, 1:3], exhibit_direction(root, root[:2] + offset))
                np.testing.assert_array_equal(captured[0][0, :4], captured[-1][0, :4])
                self.assertAlmostEqual(ref.future_pose[-1, 31], np.pi / 2 + .4, places=5)
                self.assertAlmostEqual(ref.future_pose[-1, 0], .4, places=5)
                inputs.append(captured)
            for near, far in zip(*inputs):
                torch.testing.assert_close(near, far, rtol=0, atol=1e-6)

    def test_mid_window_switch_latches_state_and_keeps_previous_packet_continuous(self):
        q = np.zeros(29)
        root = np.array([0, 0, 0.8, 1, 0, 0, 0])
        n = features("wait_neutral", 0.0, q, q, q, q, np.zeros(32), [1, 0]).shape[-1]
        spec = dict(
            mean=torch.zeros(n),
            scale=torch.ones(n),
            output_mean=torch.zeros(32),
            output_scale=torch.ones(32),
            weights=HandDecoder(n).state_dict(),
        )
        policy = StandingHandPolicy(Gesture(), spec, Gesture.names)
        self.assertIn("visitor_relative_xy", policy.masks["wait_neutral"])
        policy.warmup(0, root, q)
        previous = None
        for tick in range(42):
            skill = "wave_greet" if tick < 13 else HAND_SKILLS[0] if tick < 26 else "wait_neutral"
            joints = q + tick / 100.0
            ref = policy.step(
                skill=skill, joints=joints, joint_velocities=q, root_pose=root, visitor_xy=[1, 0]
            )
            if tick in (13, 26):
                self.assertEqual(policy.onset, tick)
                np.testing.assert_array_equal(policy.anchor[0], joints)
                self.assertIsNone(ref.future_pose)
            if ref.future_pose is not None:
                if previous is not None:
                    ix = tick + policy.warmup_ticks - previous.start_frame
                    np.testing.assert_allclose(ref.pose, previous.future_pose[ix])
                previous = ref
            ix = tick + policy.warmup_ticks - previous.start_frame
            np.testing.assert_allclose(ref.pose, previous.future_pose[ix])
