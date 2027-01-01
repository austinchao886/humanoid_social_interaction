"""Check the 86-slot tensor at the encoder boundary, independent of motion quality."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from motion_models.scripts.flow_network import IntentArm, WholeBodyFlow
from motion_models.scripts.masked_flow import (
    HISTORY, LABELS, conditioning_at, episode_observations, masked_frames, observation_masks,
)
from motion_models.scripts.masked_inference import MaskedReferencePolicy

CONFIG = Path(__file__).resolve().parents[1] / "config/config.yaml"


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = yaml.safe_load(CONFIG.read_text())
        cls.masks = observation_masks(config["observation_masks"], config["observation_version"])
        cls.std = np.linspace(0.6, 1.6, 86, dtype=np.float32)
        cls.mean = np.linspace(-12.0, -10.0, 86, dtype=np.float32)

    def frame(self, skill, xy, velocity, seconds=7.0):
        condition = conditioning_at(seconds, [{"time_s": 0, "intent": LABELS[skill]}])
        root = np.array([1, 2, 0.8, 1, 0, 0, 0])
        return masked_frames(np.arange(29), np.zeros(29), root, np.zeros(6), np.asarray(xy),
                             seconds, condition, self.mean, self.masks[skill],
                             visitor_velocity_xy=np.asarray(velocity))

    def test_visible_slots_and_hidden_values(self):
        for skill in self.masks:
            with self.subTest(skill=skill):
                base = self.frame(skill, [3, 2], [0, 0])
                near = self.frame(skill, [1.9, 2], [0, 0])
                moving = self.frame(skill, [3, 2], [-0.4, 0.3])
                self.assertEqual(base.shape, (86,))
                self.assertEqual(base[77], list(LABELS).index(skill))
                np.testing.assert_array_equal(base[:29], np.arange(29))
                if skill == "approach_visitor":
                    hidden = [69, 70, 73, 74, 75, 76, *range(78, 86)]
                    np.testing.assert_array_equal(np.flatnonzero(base == self.mean), hidden)
                    self.assertEqual(np.count_nonzero(base != self.mean), 72)
                    np.testing.assert_allclose(near[67:69], [0.9, 0])
                    np.testing.assert_allclose(moving[71:73], [-0.4, 0.3])
                    np.testing.assert_array_equal(base[hidden], self.mean[hidden])
                    np.testing.assert_array_equal(base, self.frame(skill, [3, 2], [0, 0], 13.0))
                else:
                    np.testing.assert_array_equal(base, near)
                    np.testing.assert_array_equal(base, moving)
                    np.testing.assert_array_equal(np.flatnonzero(base == self.mean), [69, 70, 71, 72])
                    self.assertEqual(np.count_nonzero(base != self.mean) - 3, 79)  # Three legacy constants.
                    np.testing.assert_array_equal(base[[73, 76, 85]], [1, 1, 0])
                    np.testing.assert_allclose(self.frame(skill, [1, 3], [0, 0])[67:69], [0, 2])

    def test_config_edit_and_legacy_checkpoint_masks(self):
        edited = {"beckon": ["robot_state", "visitor_relative_xy", "current_skill"]}
        mask = observation_masks(edited, 2)["beckon"]
        root = np.array([0, 0, 0.8, 1, 0, 0, 0])
        custom = masked_frames(np.zeros(29), np.zeros(29), root, np.zeros(6), np.array([0.9, 0]),
                               0, np.ones(9), self.mean, mask)
        np.testing.assert_allclose(custom[67:69], [0.9, 0])
        np.testing.assert_array_equal(custom[73:77], self.mean[73:77])
        for skill in ("wave_greet", "beckon"):
            legacy = observation_masks({skill: ["visitor_bearing"]}, 1)
            self.assertEqual(legacy[skill], self.masks[skill])
        for invalid in (["visitor_bearing", "visitor_relative_xy"], ["typo"]):
            with self.assertRaises(ValueError):
                observation_masks({"beckon": invalid}, 2)

    def make_checkpoint(self, masks=None):
        # A synthetic checkpoint exercises the policy's real encoder without claiming a trained approach.
        names = [f"j{i}" for i in range(29)]
        checkpoint = {
            "joint_names": names, "obs_dim": 86, "architecture": {"width": 8},
            "masked_policy": {"version": 2, "masks": self.masks if masks is None else masks, "heading_rate_deg_s": 32},
            "weights": WholeBodyFlow(86, 8).state_dict(),
            "intent_arm": IntentArm(np.zeros(14)).state_dict(),
            "initial_pose": torch.zeros(32),
            "mean_x": torch.tensor(self.mean), "std_x": torch.tensor(self.std),
            "mean_y": torch.zeros(32), "std_y": torch.ones(32),
            "reference_processing": {"body_step_rad": 0.08, "arm_step_rad": 0.08},
        }
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "fixture.pt"
        torch.save(checkpoint, path)
        return path, names, np.tile([-3, 3], (29, 1))

    def test_goodbye_shares_wave_inputs_and_plans_without_restarting_the_wave(self):
        args = self.make_checkpoint()
        greet = MaskedReferencePolicy(*args)
        other = MaskedReferencePolicy(*args, first_skill="wave_goodbye")
        self.assertNotIn("wave_goodbye", LABELS)
        self.assertEqual(other.masks["wave_goodbye"], greet.masks["wave_greet"])
        state = dict(joints=np.zeros(29), joint_velocities=np.zeros(29),
                     root_pose=np.array([0, 0, 0.8, 1, 0, 0, 0]), root_velocity=np.zeros(6),
                     torso_yaw=0.)
        for tick in range(41):
            skill = "wave_greet" if 12 <= tick < 27 else "wave_goodbye"
            visitor = [1.25 + tick * .01, np.sin(tick / 20)]
            baseline = greet.step(skill="wave_greet", visitor_xy=visitor, **state)
            actual = other.step(skill=skill, visitor_xy=visitor, **state)

            self.assertEqual(other.active_skill, skill)
            self.assertEqual(other.timeline, greet.timeline)
            np.testing.assert_array_equal(other.latest_observation, greet.latest_observation)
            np.testing.assert_array_equal(actual.pose, baseline.pose)
            if tick % 10 == 0:
                np.testing.assert_array_equal(actual.future_pose, baseline.future_pose)
                np.testing.assert_array_equal(actual.future_velocity, baseline.future_velocity)

        self.assertTrue(other.set_skill("beckon", 1.))
        self.assertFalse(other.set_skill("wave_goodbye", 1.1))
        self.assertEqual(other.active_skill, "beckon")

    def test_goodbye_requires_a_trained_wave(self):
        args = self.make_checkpoint({"beckon": self.masks["beckon"]})
        with self.assertRaisesRegex(ValueError, "wave_goodbye"):
            MaskedReferencePolicy(*args, first_skill="wave_goodbye")

    def test_encoder_history_matches_training_on_mask_switches(self):
        args = self.make_checkpoint()
        with self.assertRaisesRegex(ValueError, "Model heading"):
            MaskedReferencePolicy(*args, model_heading_skills=["typo"])
        policy = MaskedReferencePolicy(*args, model_heading_skills=["approach_visitor"])

        sample = policy.flow.sample

        def fixed_yaw(context):
            knots = sample(context)
            knots[..., 31] = 0.25
            return knots

        policy.flow.sample = fixed_yaw
        count = 131
        ticks = np.arange(count)
        times = ticks / 50
        skill_ids = np.select([ticks < 10, ticks < 60, ticks < 110], [0, 1, 2], default=0)
        schedule = [{"time_s": times[t], "intent": list(LABELS.values())[skill_ids[t]]}
                    for t in (0, 10, 60, 110)]
        condition = conditioning_at(times, schedule)
        joints = np.broadcast_to(times[:, None], (count, 29))
        root = np.tile([0, 0, 0.8, 2**-0.5, 0, 0, 2**-0.5], (count, 1))
        visitor = np.column_stack((2 + 0.4 * times, times * 0))
        rates = np.zeros((count, 6))
        features, starts = episode_observations(joints, joints, root, rates, visitor, times,
                                                condition, self.mean, self.masks)
        np.testing.assert_array_equal(starts, np.select([ticks < 60, ticks < 110], [0, 60], default=110))
        # World +X movement is local -Y at 90 degrees of pelvis yaw.
        np.testing.assert_allclose(features[60, 71:73], [0, -0.4], atol=1e-6)
        observed = []
        def record_input(module, inputs):
            observed.append(inputs[0].detach().numpy().reshape(7, 86).copy())
        policy.flow.context[0].register_forward_pre_hook(record_input)
        for tick in range(policy.warmup_ticks):
            policy.warmup(tick, root[0], joints[0])
        for i in ticks:
            policy.step(skill=list(LABELS)[skill_ids[i]], joints=joints[i], joint_velocities=joints[i],
                        root_pose=root[i], root_velocity=rates[i], visitor_xy=visitor[i],
                        torso_yaw=np.pi / 2, observation_time_s=times[i])
            if i % 10 == 0:
                # The visitor is on world +X, while measured pelvis yaw is +90 degrees.
                if policy.active_skill == "approach_visitor":
                    self.assertAlmostEqual(policy.plan[-1, 31], np.pi / 2 + 0.25, places=5)
                else:
                    self.assertLess(policy.plan[-1, 31], np.pi / 2)
                rows = np.maximum(i + HISTORY, starts[i])
                np.testing.assert_allclose(observed[-1], (features[rows] - self.mean) / self.std,
                                           rtol=0, atol=1e-6)
