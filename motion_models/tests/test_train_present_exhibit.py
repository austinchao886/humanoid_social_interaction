"""Offline presentation schedule, paired examples and checkpoint isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from common.scripts.json_files import read_json, write_json
from motion_models.scripts.presentation import CUES, PRESENT, presentation_input, schedule
from motion_models.scripts.standing_hands import (
    HAND_SKILLS, INVITE, HandDecoder, StandingHandPolicy, features, load_standing_policy,
)
from motion_models.scripts.train_invite_direction import equal_checkpoint_fields
from motion_models.scripts.train_masked_flow import digest
from motion_models.scripts.train_present_exhibit import presentation_rows, train
from motion_models.tests.test_standing_hands import Gesture
from motion_models.tests.test_train_invite_direction import NAMES, make_prior, write_episode, write_manifest


class ScheduleTests(unittest.TestCase):
    def test_fixed_cues_time_clipping_and_local_phase(self):
        clock = schedule([start for start, _ in CUES])
        np.testing.assert_array_equal(clock[:, 0], range(7))
        np.testing.assert_array_equal(clock[:, 1], 0.)
        np.testing.assert_allclose(schedule([-1, 9.25, 10.925, 19])[:, 1], [0, 0, .5, 1])
        np.testing.assert_allclose(schedule([16, 50])[:, 2], 1.)
        np.testing.assert_allclose(clock[:, 3].sum(), 16.)

    def test_direction_and_mask_are_independent_of_visitor(self):
        def encode(direction, xy):
            return features(PRESENT, [1, 6, 12], *[np.zeros(29) for _ in range(4)], np.zeros(32),
                            xy, invite_direction=direction)
        left = encode([.8, .6], [100, 0])
        self.assertEqual(left.shape, (3, 158))
        np.testing.assert_array_equal(left, encode([.8, .6], [-5, 7]))
        np.testing.assert_allclose(left[0, :4], [3, .8, .6, 1])
        np.testing.assert_allclose(encode([.8, -.6], [0, 0])[0, :4], [3, .8, -.6, -1])
        normalized = presentation_input(left, np.ones(158), np.ones(158))
        np.testing.assert_array_equal(normalized[:, -2:], 0.)
        with self.assertRaises(ValueError):
            encode([0, 0], [0, 0])

    def test_interrupt_restores_entry_heading_and_waist_and_resets_clock(self):
        weights = HandDecoder(158).state_dict()
        spec = dict(version=4, skills=[*HAND_SKILLS, INVITE, PRESENT], mask_visitor_xy=True,
                    weights=weights, present_weights=weights, mean=torch.zeros(158),
                    scale=torch.ones(158), output_mean=torch.zeros(32), output_scale=torch.ones(32))
        policy = StandingHandPolicy(Gesture(), spec, Gesture.names)
        root = np.array([1., 2., .8, np.sqrt(.5), 0, 0, np.sqrt(.5)])
        q = np.zeros(29)
        policy.warmup(0, root, q)
        state = dict(joints=q, joint_velocities=q.copy(), root_pose=root, visitor_xy=[8, 4])
        for _ in range(50):
            ref = policy.step(skill=PRESENT, exhibit_xy=[0, 2], **state)
        self.assertAlmostEqual(ref.pose[31], np.pi / 2, places=5)
        q[0] = .4
        for _ in range(100):
            ref = policy.step(skill="wait_neutral", **state)
        self.assertAlmostEqual(ref.pose[0], 0.)
        self.assertAlmostEqual(ref.pose[31], np.pi / 2, places=5)
        policy.step(skill=PRESENT, exhibit_xy=[2, 2], **state)
        self.assertEqual(policy.onset, 150)
        self.assertEqual(policy.invite_side, "right")


class PresentationTrainingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = self.root = Path(temp.name)
        prior = root / "prior.pt"
        self.state = make_prior(prior)
        self.state["standing_hands"].update(version=3, skills=[*HAND_SKILLS, INVITE])
        torch.save(self.state, prior)
        hands = root / "data/datasets/rehearsal"
        hands.mkdir(parents=True)
        schedule_rows = [dict(skill_id=s, start_s=i * .06, end_s=(i + 1) * .06)
                         for i, s in enumerate(HAND_SKILLS)]
        old = write_episode(root, "hands", dict(group_id="a", skill_schedule=schedule_rows,
                                                provenance={"parameters": {"original_split": "train"}}))
        write_manifest(hands, [dict(old, split="train", group_id="a")])
        invites = root / "invitations"
        invites.mkdir()
        params = dict(side="left", source_group="i", exhibit_xy_m=[-2., 6.])
        invite = write_episode(invites, "invite", dict(group_id="i", skill_schedule=[{"skill_id": INVITE}],
                                                       provenance={"parameters": params}))
        write_manifest(invites, [invite])
        self.collection = root / "present"
        self.collection.mkdir()
        path = self.collection / "case.npz"
        q = np.zeros((800, 29))
        root_pose = np.tile([2., 3., .79], (800, 1))
        root_pose[1:, 0] = -8.  # Only the entry position should define the direction.
        quat = np.tile([np.sqrt(.5), 0., 0., np.sqrt(.5)], (800, 1))
        np.savez(path, time_s=np.arange(800) / 50, joint_names=NAMES, measured_joint_pos_rad=q,
                 measured_joint_vel_rad_s=q, measured_root_position_m=root_pose, measured_root_quat_wxyz=quat,
                 reference_joint_pos_rad=q + .1, reference_root_quat_wxyz=quat)
        meta = self.collection / "case.json"
        write_json(meta, dict(episode_id="case", group_id="one", timing=dict(alignment="reference_at_t_measured_at_t"),
                              skill_schedule=[dict(start_s=0, end_s=16, skill_id=PRESENT)],
                              provenance=dict(parameters=dict(gesture_cues_s=CUES, active_arm="left",
                                                              poster_target_xyz_m=[-2., 6., 1.4]))))
        self.record = dict(episode_id="case", trajectory_path=path.name, trajectory_sha256=digest(path),
                           metadata_path=meta.name, metadata_sha256=digest(meta))
        write_manifest(self.collection, [self.record])
        self.cfg = dict(prior=str(prior), collection=str(self.collection), rehearsal=str(hands),
                        invitations=str(invites), expected_episodes=1, seed=26, updates=2, learning_rate=.001)

    def test_rows_entry_frame_and_bad_evidence(self):
        rows, groups = presentation_rows(self.collection, self.state)
        self.assertEqual(groups, ["one"])
        x, y = rows["case"]
        np.testing.assert_allclose(x[:, :, 1], .6)
        np.testing.assert_allclose(x[:, :, 2], .8)
        np.testing.assert_allclose(y[:, :, 31], 0., atol=1e-6)
        write_manifest(self.collection, [self.record, self.record])
        with self.assertRaises(ValueError):
            presentation_rows(self.collection, self.state)
        write_manifest(self.collection, [dict(self.record, trajectory_sha256="bad")])
        with self.assertRaisesRegex(ValueError, "digest"):
            presentation_rows(self.collection, self.state)
        path = self.collection / "case.json"
        meta = read_json(path)
        meta["provenance"]["parameters"]["gesture_cues_s"].pop()
        write_json(path, meta)
        write_manifest(self.collection, [dict(self.record, metadata_sha256=digest(path))])
        with self.assertRaisesRegex(ValueError, "schedule"):
            presentation_rows(self.collection, self.state)

    def test_seeded_two_steps_keep_old_weights_and_enable_new_skill(self):
        train(self.cfg, self.root / "one")
        train(self.cfg, self.root / "two")
        checkpoint = self.root / "one/checkpoint.pt"
        self.assertEqual(digest(checkpoint), digest(self.root / "two/checkpoint.pt"))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        spec = saved["standing_hands"]
        self.assertTrue(equal_checkpoint_fields(spec["weights"], self.state["standing_hands"]["weights"]))
        self.assertFalse(equal_checkpoint_fields(spec["weights"], spec["present_weights"]))
        self.assertTrue(equal_checkpoint_fields(saved["weights"], self.state["weights"]))
        policy = load_standing_policy(checkpoint, NAMES, np.tile([-3., 3.], (29, 1)))
        self.assertIn(PRESENT, policy.masks)
        with self.assertRaises(ValueError):
            train(dict(self.cfg, expected_episodes=18), self.root / "incomplete")
