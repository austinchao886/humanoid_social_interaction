import unittest

import numpy as np
import torch

from motion_models.scripts.masked_inference import Reference
from motion_models.scripts.standing_hands import (
    HAND_SKILLS,
    HandDecoder,
    StandingHandPolicy,
    features,
    visitor_local_xy,
)


class Gesture:
    masks = {"wave_greet": ["robot_state"]}
    limits = np.tile([-2.0, 2.0], (29, 1))
    warmup_ticks = 175
    latest_observation = np.zeros(86)

    def __init__(self):
        self.tick = -1

    def warmup(self, tick, root, joints):
        return Reference(np.zeros(32), np.zeros(29), 0, None, None)

    def step(self, **state):
        self.tick += 1
        first = max(0, self.tick - 2)
        plan = np.full((self.tick + 61 - first, 32), 0.2) if self.tick % 10 == 0 else None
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
                policy = StandingHandPolicy(Gesture(), spec)
                self.assertNotIn("visitor_relative_xy", policy.masks[skill])
                policy.warmup(0, root, q)
                plans.append(policy.step(skill=skill, joints=q, joint_velocities=q,
                                         root_pose=root, visitor_xy=xy).future_pose)
            np.testing.assert_array_equal(plans[0], plans[1])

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
        policy = StandingHandPolicy(Gesture(), spec)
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
