"""Fit hand-skill references to grouped, paired Dataset Contract recordings."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common.scripts.config import read_yaml_config
from common.scripts.json_files import write_json
from motion_models.scripts.train_masked_flow import digest
from motion_models.scripts.masked_flow import pelvis_angles
from motion_models.scripts.standing_hands import HAND_SKILLS, HandDecoder, features, visitor_local_xy


def read_split(dataset, split, names, neutral, *, mask_visitor_xy=False):
    root = dataset.parents[2]
    features_by_time = []
    targets = []
    skills = []
    count = 0
    for line in (dataset / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] != split:
            continue
        count += 1
        path = root / row["trajectory_path"]
        metadata = root / row["metadata_path"]
        if digest(path) != row["trajectory_sha256"] or digest(metadata) != row["metadata_sha256"]:
            raise ValueError("Training data hash changed")
        meta = json.loads(metadata.read_text())
        if row["group_id"] != meta["group_id"] or split != meta["provenance"]["parameters"]["original_split"]:
            raise ValueError("Selection differs from the original source grouping or split")
        with np.load(path, allow_pickle=False) as ep:
            if ep["joint_names"].tolist() != names:
                raise ValueError("Checkpoint and training joint orders differ")
            t = ep["time_s"]
            q = ep["measured_joint_pos_rad"]
            dq = ep["measured_joint_vel_rad_s"]
            root_pose = np.column_stack((ep["measured_root_position_m"], ep["measured_root_quat_wxyz"]))
            visitor = ep["visitor_position_xy_m"][:, 0]
            target = np.column_stack(
                (ep["reference_joint_pos_rad"], pelvis_angles(ep["reference_root_quat_wxyz"]))
            )
            schedule = meta["skill_schedule"]
            for index, command in enumerate(schedule):
                skill = command["skill_id"]
                if skill not in HAND_SKILLS:
                    continue
                start, stop = np.searchsorted(t, [command["start_s"], command["end_s"]])
                initial = (q[start], dq[start], target[start - 1] if start else neutral)
                from_wave = index > 0 and schedule[index - 1]["skill_id"] == "wave_greet"
                first = start
                if (
                    skill == "offer_handshake"
                    and from_wave
                    and meta["provenance"]["parameters"]["teacher_entry"] == "full_reach"
                ):
                    # These primary captures restart from a low hand. Use their held offer and
                    # learn the moving wave-to-offer from the elevated-entry captures.
                    first += 100
                for tick in range(first, stop, 5):
                    indices = tick + np.array([0, 2, 5, 10, 16, 24, 36, 48, 60])
                    indices = indices[indices < stop]
                    local = visitor_local_xy(root_pose[tick], visitor[tick], mask_visitor_xy=mask_visitor_xy)
                    x = features(skill, t[indices] - t[start], q[tick], dq[tick], *initial, local, from_wave)
                    features_by_time.append(x)
                    targets.append(target[indices])
                    skills.extend([skill] * len(indices))
    return (
        np.concatenate(features_by_time),
        np.concatenate(targets).astype(np.float32),
        np.asarray(skills),
        count,
    )


def train(dataset, prior, output, settings):
    state = torch.load(prior, map_location="cpu", weights_only=True)
    if output.exists():
        raise FileExistsError(output)
    seed = settings["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    mask_visitor_xy = settings.get("mask_visitor_xy", False)
    if not isinstance(mask_visitor_xy, bool):
        raise ValueError("mask_visitor_xy must be a boolean")

    def load_split(split):
        return read_split(
            dataset, split, state["joint_names"], state["initial_pose"].numpy(), mask_visitor_xy=mask_visitor_xy
        )

    x, y, labels, n = load_split("train")
    vx, vy, vlabels, nv = load_split("val")
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std(axis=0, dtype=np.float64).astype(np.float32), 0.1)
    ym = np.median(y, axis=0)
    ys = np.maximum(y.std(axis=0), 0.08)
    x_t = torch.from_numpy((x - mean) / scale)
    y_t = torch.from_numpy((y - ym) / ys)
    vx_t = torch.from_numpy((vx - mean) / scale)
    model = HandDecoder(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=0.0001)
    pools = [np.flatnonzero(labels == s) for s in HAND_SKILLS]
    best = float("inf")
    history = []
    for step in range(1, settings["updates"] + 1):
        indices = np.concatenate([rng.choice(pool, settings["samples_per_skill"]) for pool in pools])
        pred = model(x_t[indices])
        loss = F.smooth_l1_loss(pred, y_t[indices], beta=0.2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100:
            continue
        with torch.no_grad():
            estimate = np.concatenate([model(chunk).numpy() for chunk in vx_t.split(1024)]) * ys + ym
        errors = {
            s: float(np.abs(estimate[vlabels == s, :29] - vy[vlabels == s, :29]).mean()) for s in HAND_SKILLS
        }
        score = float(np.mean(list(errors.values())))
        history.append(dict(step=step, validation_joint_mae=errors))
        if score < best:
            best = score
            chosen = step
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    state["standing_hands"] = dict(
        version=2 if mask_visitor_xy else 1,
        skills=list(HAND_SKILLS),
        weights=weights,
        mean=torch.from_numpy(mean),
        scale=torch.from_numpy(scale),
        output_mean=torch.from_numpy(ym),
        output_scale=torch.from_numpy(ys),
        dataset_sha256=digest(dataset / "manifest.jsonl"),
        prior_sha256=digest(prior),
    )
    if mask_visitor_xy:
        state["standing_hands"]["mask_visitor_xy"] = True
    model.load_state_dict(weights)
    tx, ty, tlabels, nt = load_split("test")
    with torch.inference_mode():
        test_x = torch.from_numpy((tx - mean) / scale)
        test_pred = np.concatenate([model(chunk).numpy() for chunk in test_x.split(1024)]) * ys + ym
    right_arm = [
        i
        for i, name in enumerate(state["joint_names"])
        if name.startswith("right_") and any(j in name for j in ("shoulder", "elbow", "wrist"))
    ]
    test_errors = {}
    for skill in HAND_SKILLS:
        error = np.abs(test_pred[tlabels == skill, :29] - ty[tlabels == skill, :29])
        test_errors[skill] = dict(
            all_joints_rad=float(error.mean()), right_arm_rad=float(error[:, right_arm].mean())
        )
    output.mkdir(parents=True)
    torch.save(state, output / "checkpoint.pt")
    report = dict(
        training_episodes=n,
        validation_episodes=nv,
        test_episodes=nt,
        test_mae=test_errors,
        training_examples=dict(Counter(labels)),
        validation_examples=dict(Counter(vlabels)),
        selected_step=chosen,
        validation_mae_rad=best,
        validation_history=history,
        settings=settings,
        dataset=dataset.name,
        dataset_sha256=digest(dataset / "manifest.jsonl"),
        checkpoint_sha256=digest(output / "checkpoint.pt"),
        prior_sha256=digest(prior),
    )
    write_json(output / "training.json", report, indent=2)
    print(chosen, best, report["checkpoint_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--config", type=Path, default=Path("motion_models/config/standing_hands_v1.yaml"))
    args = cli.parse_args()
    cfg = read_yaml_config(args.config)
    train(Path(cfg["dataset"]), Path(cfg["prior"]), args.output, cfg["training"])
