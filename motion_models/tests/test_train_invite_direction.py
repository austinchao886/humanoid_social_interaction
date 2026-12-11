"""Exercise invitation fitting, serialization and inference using local synthetic episodes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from common.scripts.json_files import read_json, write_json
from motion_models.scripts.flow_network import IntentArm, WholeBodyFlow
from motion_models.scripts.standing_hands import HAND_SKILLS, INVITE, HandDecoder, load_standing_policy
from motion_models.scripts.train_invite_direction import invitation_rows, train
from motion_models.scripts.train_masked_flow import digest


NAMES = [f"joint_{i}" for i in range(29)]
NAMES[12] = "waist_yaw_joint"


def make_prior(path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        state = dict(
            joint_names=NAMES, obs_dim=86, architecture={"width": 4}, weights=WholeBodyFlow(86, 4).state_dict(),
            intent_arm=IntentArm(torch.zeros(14)).state_dict(), initial_pose=torch.zeros(32),
            mean_x=torch.zeros(86), std_x=torch.ones(86), mean_y=torch.zeros(32), std_y=torch.ones(32),
            reference_processing={"body_step_rad": .1, "arm_step_rad": .1},
            masked_policy={"version": 1, "heading_rate_deg_s": 30,
                           "masks": {skill: ["visitor_bearing"] for skill in ("wave_greet", "beckon")}},
            standing_hands=dict(version=2, skills=list(HAND_SKILLS), mask_visitor_xy=True,
                                weights=HandDecoder(158).state_dict(), mean=torch.zeros(158),
                                scale=torch.ones(158), output_mean=torch.zeros(32), output_scale=torch.ones(32)),
        )
    torch.save(state, path)
    return state


def write_episode(root, name, metadata):
    count = 10
    joints = np.arange(count * 29, dtype=np.float32).reshape(count, 29) / 1000
    roots = np.tile([9., -8., .8], (count, 1))
    roots[0] = [2., 3., .8]
    quats = np.tile([1., 0., 0., 0.], (count, 1))
    quats[0] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]  # Entry faces world +Y.
    trajectory = root / f"{name}.npz"
    np.savez(trajectory, joint_names=NAMES, time_s=np.arange(count) / 50, measured_joint_pos_rad=joints,
             measured_joint_vel_rad_s=np.ones_like(joints), measured_root_position_m=roots,
             measured_root_quat_wxyz=quats, reference_joint_pos_rad=joints + .1,
             reference_root_quat_wxyz=quats, visitor_position_xy_m=np.full((count, 1, 2), 11.))
    meta = root / f"{name}.json"
    write_json(meta, dict(episode_id=name, **metadata))
    return dict(episode_id=name, trajectory_path=trajectory.name, trajectory_sha256=digest(trajectory),
                metadata_path=meta.name, metadata_sha256=digest(meta))


def write_manifest(folder, rows):
    (folder / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


class InviteTrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prior = self.root / "prior.pt"
        self.state = make_prior(self.prior)
        self.invites = self.root / "invitations"
        self.invites.mkdir()
        self.rows = []
        for name, group in (("a", "source-1"), ("b", "source-2"), ("c", "source-2")):
            meta = dict(group_id=group, skill_schedule=[{"skill_id": INVITE}],
                        provenance={"parameters": {"side": "left", "source_group": group, "exhibit_xy_m": [-2., 6.]}})
            self.rows.append(write_episode(self.invites, name, meta))
        write_manifest(self.invites, self.rows)
        # Rehearsal selection paths are relative to its Data Collection root.
        self.rehearsal = self.root / "data/datasets/rehearsal"
        self.rehearsal.mkdir(parents=True)
        self.old_rows = []
        for split in ("train", "test"):
            schedule = [dict(skill_id=s, start_s=i * .06, end_s=(i + 1) * .06) for i, s in enumerate(HAND_SKILLS)]
            meta = dict(group_id=split, skill_schedule=schedule, provenance={"parameters": {"original_split": split}})
            self.old_rows.append(dict(write_episode(self.root, split, meta), split=split, group_id=split))
        write_manifest(self.rehearsal, self.old_rows)
        self.cfg = dict(prior=str(self.prior), collection=str(self.invites), rehearsal=str(self.rehearsal),
                        expected_episodes=3, development_holdout_group="source-2", seed=26, updates=1,
                        learning_rate=.0007)

    def test_manifest_rows_use_normalized_entry_bearing_and_mask_visitor(self):
        rows = invitation_rows(self.invites, self.state)
        self.assertEqual([(group, name) for group, name, _, _ in rows],
                         [("source-1", "a"), ("source-2", "b"), ("source-2", "c")])
        for _, _, inputs, targets in rows:
            self.assertEqual(inputs.shape[1:], (2, 158))
            self.assertEqual(targets.shape, (*inputs.shape[:2], 32))
            # Exhibit minus entry pelvis is (-4, 3) in world and (3, 4) in the pelvis.
            np.testing.assert_allclose(inputs[..., 1], .6)
            np.testing.assert_allclose(inputs[..., 2], .8)
            np.testing.assert_array_equal(inputs[..., 156:], 0.)
            # Include observations after the pelvis moved and changed heading.
            self.assertGreater(np.ptp(inputs[..., 8]), 0.)

    def test_missing_manifest_or_metadata_fields(self):
        write_manifest(self.invites, [{k: v for k, v in self.rows[0].items() if k != "metadata_path"}])
        with self.assertRaisesRegex(KeyError, "metadata_path"):
            invitation_rows(self.invites, self.state)
        row = self.rows[0]
        path = self.invites / row["metadata_path"]
        meta = read_json(path)
        del meta["provenance"]["parameters"]["exhibit_xy_m"]
        write_json(path, meta)
        write_manifest(self.invites, [dict(row, metadata_sha256=digest(path))])
        with self.assertRaisesRegex(KeyError, "exhibit_xy_m"):
            invitation_rows(self.invites, self.state)

    def test_mismatched_manifest_episode_id(self):
        write_manifest(self.invites, [dict(self.rows[0], episode_id="other")])
        with self.assertRaisesRegex(ValueError, "episode IDs differ"):
            invitation_rows(self.invites, self.state)

    def test_rehearsal_split_must_match_metadata(self):
        row = self.old_rows[0]
        path = self.root / row["metadata_path"]
        meta = read_json(path)
        meta["provenance"]["parameters"]["original_split"] = "test"
        write_json(path, meta)
        write_manifest(self.rehearsal, [dict(row, metadata_sha256=digest(path)), self.old_rows[1]])
        with self.assertRaisesRegex(ValueError, "grouping or split"):
            train(self.cfg, self.root / "bad")
        self.assertFalse((self.root / "bad").exists())

    def test_missing_holdout_group_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonempty group holdout"):
            train(dict(self.cfg, development_holdout_group="absent"), self.root / "bad")

    def test_seeded_fit_freezes_prior_is_reproducible_and_runs_invitation(self):
        first = self.root / "first"
        second = self.root / "second"
        train(self.cfg, first)
        train(self.cfg, second)
        report = read_json(first / "training.json")
        self.assertEqual(report["development_train_episodes"], 1)
        self.assertEqual(report["development_val_ids"], ["b", "c"])
        self.assertEqual(report["final_fit_episodes"], 3)
        self.assertEqual(report["selected_updates"], 1)
        checkpoint = first / "checkpoint.pt"
        self.assertEqual(digest(checkpoint), report["checkpoint_sha256"])
        self.assertEqual(digest(checkpoint), digest(second / "checkpoint.pt"))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        decoder = saved.pop("standing_hands")
        prior = torch.load(self.prior, map_location="cpu", weights_only=True)
        old_decoder = prior.pop("standing_hands")
        # Independent comparison of every field, including nested gesture tensors and metadata.
        self.assertEqual(saved.keys(), prior.keys())
        for key, value in prior.items():
            with self.subTest(field=key):
                if torch.is_tensor(value) or key in ("weights", "intent_arm"):
                    torch.testing.assert_close(saved[key], value, rtol=0, atol=0)
                else:
                    self.assertEqual(saved[key], value)
        self.assertTrue(any(not torch.equal(value, old_decoder["weights"][key])
                            for key, value in decoder["weights"].items()))

        policy = load_standing_policy(checkpoint, NAMES, np.tile([-3., 3.], (29, 1)))
        self.assertIn(INVITE, policy.decoder_skills)
        root = np.array([0., 0., .8, 1., 0., 0., 0.])
        joints = np.zeros(29)
        for tick in range(policy.warmup_ticks):
            policy.warmup(tick, root, joints)
        result = policy.step(skill=INVITE, exhibit_xy=[-1., 1.], root_pose=root, root_velocity=np.zeros(6),
                             joints=joints, joint_velocities=joints, visitor_xy=[1., 0.], torso_yaw=0.)
        self.assertEqual(policy.active_skill, INVITE)
        self.assertEqual(result.future_pose.shape, (61, 32))
        self.assertTrue(np.isfinite(result.future_pose).all())
