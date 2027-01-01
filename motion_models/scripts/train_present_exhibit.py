"""Fit a copy of the 158-input decoder to the fixed presentation schedule."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from common.scripts.config import read_yaml_config
from common.scripts.json_files import read_json, write_json
from motion_models.scripts.masked_flow import pelvis_angles, wrap
from motion_models.scripts.presentation import CUES, DURATION, PRESENT, presentation_input
from motion_models.scripts.standing_hands import (
    HAND_SKILLS, INVITE, HandDecoder, decoder_input, exhibit_direction, features,
)
from motion_models.scripts.train_invite_direction import as_tensor, equal_checkpoint_fields, invitation_rows
from motion_models.scripts.train_masked_flow import digest
from motion_models.scripts.train_standing_hands import read_split


def presentation_rows(collection, state):
    """Build 50 Hz targets with state from the replan, never from a future frame."""
    episodes = {}
    groups = set()
    for line in (collection / "manifest.jsonl").read_text().splitlines():
        record = json.loads(line)
        key = record["episode_id"]
        path = collection / record["trajectory_path"]
        meta = collection / record["metadata_path"]
        if digest(path) != record["trajectory_sha256"] or digest(meta) != record["metadata_sha256"]:
            raise ValueError(f"Presentation digest mismatch for {key}")
        info = read_json(meta, reject_nonfinite=True)
        case = info["provenance"]["parameters"]
        if (info["episode_id"] != key or key in episodes or not info["group_id"]
                or info["skill_schedule"] != [dict(start_s=0, end_s=DURATION, skill_id=PRESENT)]
                or info["timing"]["alignment"] != "reference_at_t_measured_at_t"
                or tuple(map(tuple, case["gesture_cues_s"])) != CUES):
            raise ValueError(f"Unexpected presentation schedule, alignment or ID for {key}")
        groups.add(info["group_id"])
        with np.load(path, allow_pickle=False) as ep:
            t = ep["time_s"]
            if (ep["joint_names"].tolist() != state["joint_names"]
                    or t.shape != (int(50 * DURATION),) or not np.allclose(t, np.arange(len(t)) / 50)):
                raise ValueError(f"Expected aligned 50 Hz presentation and checkpoint joint order for {key}")
            q = ep["measured_joint_pos_rad"]
            dq = ep["measured_joint_vel_rad_s"]
            root = np.r_[ep["measured_root_position_m"][0], ep["measured_root_quat_wxyz"][0]]
            direction = exhibit_direction(root, case["poster_target_xyz_m"][:2])
            if case["active_arm"] != ("left" if direction[1] > 0 else "right"):
                raise ValueError("Inconsistent presentation arm and exhibit direction")
            poses = np.column_stack((ep["reference_joint_pos_rad"], pelvis_angles(ep["reference_root_quat_wxyz"])))
            poses[:, 31] = wrap(poses[:, 31] - pelvis_angles(root[3:])[2])
        anchor = state["initial_pose"].numpy().copy()
        anchor[31] = 0.
        inputs, targets = [], []
        for tick in range(0, len(t), 10):
            # Adjacent pairs cover all offsets in the same window used online.
            frames = np.arange(max(tick - 2, 0), min(tick + 60, len(t) - 1), 2)
            pair = np.column_stack((frames, frames + 1)).ravel()
            x = features(PRESENT, t[pair], q[tick], dq[tick], q[0], dq[0], anchor,
                         np.zeros(2), invite_direction=direction)
            inputs.append(x.reshape(-1, 2, 158))
            targets.append(poses[pair].reshape(-1, 2, 32))
        episodes[key] = (np.concatenate(inputs), np.concatenate(targets))
    return episodes, sorted(groups)


def rehearsal_inputs(cfg, state):
    """Sample old tasks evenly for distillation while fitting the presentation weights."""
    base = state["standing_hands"]
    mean, scale = base["mean"].numpy(), base["scale"].numpy()
    x, _, labels, _ = read_split(Path(cfg["rehearsal"]), "train", state["joint_names"],
                                  state["initial_pose"].numpy(), mask_visitor_xy=True)
    hand_x = decoder_input(x, mean, scale, False)
    pools = [hand_x[labels == skill] for skill in HAND_SKILLS]
    invitations = invitation_rows(Path(cfg["invitations"]), state)
    invite_x = np.concatenate([row[2][:, 0] for row in invitations])
    pools.append(decoder_input(invite_x, mean, scale, True))
    if any(len(pool) == 0 for pool in pools):
        raise ValueError("Expected all four prior standing skills")
    return [as_tensor(pool) for pool in pools]


def fit(cfg, state, episodes, pools):
    base = state["standing_hands"]
    raw = np.concatenate([x for x, _ in episodes.values()])
    x = as_tensor(presentation_input(raw.reshape(-1, 158), base["mean"].numpy(),
                                     base["scale"].numpy())).reshape(-1, 2, 158)
    poses = as_tensor(np.concatenate([y for _, y in episodes.values()]))
    y = (poses - base["output_mean"]) / base["output_scale"]
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Nonfinite presentation features or targets")
    teacher = HandDecoder(158)
    teacher.load_state_dict(base["weights"])
    model = deepcopy(teacher)
    with torch.no_grad():
        prior = [teacher(pool) for pool in pools]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["updates"], eta_min=cfg["learning_rate"] * .05)
    for _ in range(cfg["updates"]):
        ids = torch.randint(len(x), (192,))
        inputs = x[ids].clone()
        inputs[:, :, 8:156] += .035 * torch.randn(len(ids), 1, 148)
        pred = model(inputs)
        target = y[ids]
        old = [torch.randint(len(pool), (16,)) for pool in pools]
        old_x = torch.cat([a[i] for a, i in zip(pools, old)])
        old_y = torch.cat([a[i] for a, i in zip(prior, old)])
        loss = (F.smooth_l1_loss(pred, target, beta=.2)
                + .15 * F.smooth_l1_loss(5 * pred.diff(dim=1), 5 * target.diff(dim=1), beta=.2)
                + .15 * F.smooth_l1_loss(model(old_x), old_y, beta=.2))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        lr.step()
    with torch.no_grad():
        err = model(x[:, 0]) * base["output_scale"] + base["output_mean"] - poses[:, 0]
    return model.state_dict(), float(err[:, :29].abs().mean())


def train(cfg, dest):
    if dest.exists():
        raise FileExistsError(dest)
    prior, collection = Path(cfg["prior"]), Path(cfg["collection"])
    state = torch.load(prior, map_location="cpu", weights_only=True)
    base = state["standing_hands"]
    if (base["version"] != 3 or tuple(base["skills"]) != HAND_SKILLS + (INVITE,)
            or not base["mask_visitor_xy"] or len(base["mean"]) != 158):
        raise ValueError("Expected a visitor-masked invitation checkpoint")
    episodes, groups = presentation_rows(collection, state)
    if len(episodes) != cfg["expected_episodes"] or not episodes or cfg["updates"] <= 0:
        raise ValueError("Incomplete presentation collection or invalid update count")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    weights, error = fit(cfg, state, episodes, rehearsal_inputs(cfg, state))
    if not np.isfinite(error):
        raise ValueError("Nonfinite training loss")
    base.update(version=4, skills=[*HAND_SKILLS, INVITE, PRESENT], present_weights=weights)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        checkpoint = stage / "checkpoint.pt"
        torch.save(state, checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        original = torch.load(prior, map_location="cpu", weights_only=True)
        spec = saved["standing_hands"]
        spec.pop("present_weights")
        for key in ("version", "skills"):
            spec[key] = original["standing_hands"][key]
        if not equal_checkpoint_fields(original, saved):
            raise ValueError("Prior checkpoint fields changed")
        write_json(stage / "training.json", dict(
            settings=cfg, episodes=sorted(episodes), source_groups=groups, train_joint_mae_rad=error,
            frozen_prior_verified=True, prior_sha256=digest(prior), checkpoint_sha256=digest(checkpoint),
            manifests={key: digest(Path(cfg[key]) / "manifest.jsonl")
                       for key in ("collection", "rehearsal", "invitations")}), indent=2)
        stage.rename(dest)
    print("Saved", dest, "training joint MAE (rad)", error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("motion_models/config/present_exhibit_v1.yaml"))
    args = parser.parse_args()
    train(read_yaml_config(args.config), args.output)
