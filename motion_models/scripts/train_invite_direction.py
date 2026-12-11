"""Warm-start the v3 standing decoder on synchronized invitation references."""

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
from motion_models.scripts.standing_hands import (
    HAND_SKILLS, INVITE, HandDecoder, decoder_input, exhibit_direction, features,
)
from motion_models.scripts.train_masked_flow import digest
from motion_models.scripts.train_standing_hands import read_split


def invitation_rows(collection, state):
    episodes = []
    for line in (collection / "manifest.jsonl").read_text().splitlines():
        record = json.loads(line)
        trajectory = collection / record["trajectory_path"]
        metadata = collection / record["metadata_path"]
        if digest(trajectory) != record["trajectory_sha256"] or digest(metadata) != record["metadata_sha256"]:
            raise ValueError("Invitation episode hash mismatch")
        meta = read_json(metadata)
        if meta["episode_id"] != record["episode_id"]:
            raise ValueError("Invitation metadata and manifest episode IDs differ")
        case = meta["provenance"]["parameters"]
        if ([command["skill_id"] for command in meta["skill_schedule"]] != [INVITE]
                or not meta["group_id"] or meta["group_id"] != case["source_group"]):
            raise ValueError("Unexpected invitation schedule or source group")

        with np.load(trajectory, allow_pickle=False) as ep:
            if ep["joint_names"].tolist() != state["joint_names"]:
                raise ValueError("Checkpoint and invitation joint orders differ")
            times = ep["time_s"]
            joints = ep["measured_joint_pos_rad"]
            velocity = ep["measured_joint_vel_rad_s"]
            root = np.r_[ep["measured_root_position_m"][0], ep["measured_root_quat_wxyz"][0]]
            direction = exhibit_direction(root, case["exhibit_xy_m"])
            targets = np.column_stack((ep["reference_joint_pos_rad"], pelvis_angles(ep["reference_root_quat_wxyz"])))
            targets[:, 31] = wrap(targets[:, 31] - pelvis_angles(root[3:])[2])
            anchor = state["initial_pose"].numpy().copy()
            anchor[31] = 0.
            inputs, outputs = [], []
            # Adjacent target pairs at each lookahead allow a velocity-matching loss.
            offsets = np.arange(0, 61, 3)
            for tick in range(0, len(times) - 1, 5):
                indices = tick + offsets[tick + offsets + 1 < len(times)]
                pairs = np.column_stack((indices, indices + 1)).ravel()
                x = features(
                    INVITE, times[pairs], joints[tick], velocity[tick], joints[0], velocity[0], anchor,
                    np.zeros(2), invite_direction=direction, turn_side=case["side"],
                )
                inputs.append(x.reshape(-1, 2, 158))
                outputs.append(targets[pairs].reshape(-1, 2, 32))
        episodes.append((meta["group_id"], record["episode_id"], np.concatenate(inputs), np.concatenate(outputs)))
    return episodes


def as_tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def equal_checkpoint_fields(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_checkpoint_fields(left[k], right[k]) for k in left)
    if torch.is_tensor(left):
        return torch.equal(left, right)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_checkpoint_fields(a, b) for a, b in zip(left, right))
    return left == right


def train(cfg, dest):
    if dest.exists():
        raise FileExistsError(dest)
    prior, collection, rehearsal = (Path(cfg[k]) for k in ("prior", "collection", "rehearsal"))
    state = torch.load(prior, map_location="cpu", weights_only=True)
    base = state["standing_hands"]
    if base["version"] != 2 or not base["mask_visitor_xy"] or len(base["mean"]) != 158:
        raise ValueError("Expected the v3 visitor-masked standing checkpoint")
    torch.set_num_threads(2)
    mean, scale, output_mean, output_scale = [
        base[k].numpy() for k in ("mean", "scale", "output_mean", "output_scale")
    ]
    episodes = invitation_rows(collection, state)
    expected = cfg.get("expected_episodes", 28)
    if len(episodes) != expected or len({row[1] for row in episodes}) != expected:
        raise ValueError(f"Expected {expected} distinct admitted invitation episodes")

    def invitation_split(rows):
        raw_x = np.concatenate([row[2] for row in rows])
        normalized = decoder_input(raw_x.reshape(-1, 158), mean, scale, True)
        y = np.concatenate([row[3] for row in rows])
        return as_tensor(normalized.reshape(-1, 2, 158)), as_tensor((y - output_mean) / output_scale)

    def rehearsal_split(split):
        x, y, labels, _ = read_split(
            rehearsal, split, state["joint_names"], state["initial_pose"].numpy(), mask_visitor_xy=True,
        )
        return as_tensor((x - mean) / scale), as_tensor((y - output_mean) / output_scale), labels

    old_x, old_y, labels = rehearsal_split("train")
    test_x, test_y, test_labels = rehearsal_split("test")
    skill_indices = [np.flatnonzero(labels == skill) for skill in HAND_SKILLS]
    prior_net = HandDecoder(158)
    prior_net.load_state_dict(base["weights"])
    with torch.no_grad():
        prior_targets = prior_net(old_x)
    held = cfg["development_holdout_group"]
    train_rows = [row for row in episodes if row[0] != held]
    val_rows = [row for row in episodes if row[0] == held]
    if not train_rows or not val_rows or cfg["updates"] <= 0:
        raise ValueError("Expected a nonempty group holdout, training set and positive update budget")
    val_x, val_y = invitation_split(val_rows)
    history = []

    def fit(rows, updates, select):
        torch.manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        x, y = invitation_split(rows)
        model = deepcopy(prior_net)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=.0001)
        best = float("inf")
        chosen = updates
        for step in range(1, updates + 1):
            indices = rng.integers(len(x), size=192)
            inputs = x[indices].clone()
            # Both adjacent targets share one robot observation with the same tracking noise.
            inputs[:, :, 8:156] += torch.randn(len(inputs), 1, 148) * .10
            pred = model(inputs)
            target = y[indices]
            old = np.concatenate([rng.choice(pool, 48) for pool in skill_indices])
            old_pred = model(old_x[old])
            loss = (F.smooth_l1_loss(pred, target, beta=.25)
                    + .14 * F.smooth_l1_loss(5 * (pred[:, 1] - pred[:, 0]),
                                             5 * (target[:, 1] - target[:, 0]), beta=.2)
                    + .55 * F.smooth_l1_loss(old_pred, old_y[old], beta=.2)
                    + .5 * F.smooth_l1_loss(old_pred, prior_targets[old], beta=.2))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            if select and (step % 500 == 0 or step == updates):
                with torch.no_grad():
                    diff = (model(val_x[:, 0]) - val_y[:, 0]).abs().numpy() * output_scale
                score = float(diff.mean())
                history.append(dict(step=step, holdout_reference_mae_rad=score))
                if score < best:
                    best, chosen = score, step
        return model, chosen

    _, steps = fit(train_rows, cfg["updates"], True)
    model, _ = fit(episodes, steps, False)
    old_errors = {}
    with torch.no_grad():
        for key, net in (("v3", prior_net), ("candidate", model)):
            errors = (net(test_x) - test_y).abs().numpy() * output_scale
            old_errors[key] = {skill: float(errors[test_labels == skill, :29].mean()) for skill in HAND_SKILLS}

    base.update(
        version=3, skills=list((*HAND_SKILLS, INVITE)), weights=model.state_dict(),
        invite_prior_sha256=digest(prior), invite_collection_sha256=digest(collection / "manifest.jsonl"),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        checkpoint = stage / "checkpoint.pt"
        torch.save(state, checkpoint)
        original = torch.load(prior, map_location="cpu", weights_only=True)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        original.pop("standing_hands")
        saved.pop("standing_hands")
        if not equal_checkpoint_fields(original, saved):
            raise ValueError("Gesture checkpoint changed")
        write_json(stage / "training.json", dict(
            settings=cfg, selected_updates=steps, holdout_group=held, development_train_episodes=len(train_rows),
            development_val_ids=[row[1] for row in val_rows], validation_history=history,
            final_fit_episodes=len(episodes), rehearsal_test_joint_mae_rad=old_errors, frozen_gesture_verified=True,
            prior_sha256=digest(prior), collection_sha256=base["invite_collection_sha256"],
            rehearsal_manifest_sha256=digest(rehearsal / "manifest.jsonl"), checkpoint_sha256=digest(checkpoint),
        ), indent=2)
        stage.rename(dest)
    print("Saved", dest, steps, old_errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("motion_models/config/invite_direction_v1.yaml"))
    args = parser.parse_args()
    train(read_yaml_config(args.config), args.output)
