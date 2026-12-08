"""Fine-tune MLP100 on measured G1 histories paired with the pre-SONIC reference."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from motion_models.scripts.flow_network import whole_body_policy, IntentArm
from motion_models.scripts.masked_flow import (
    HISTORY, KNOTS, LABELS, conditioning_at, episode_observations, observation_masks, pelvis_angles, schedule_for, wrap,
)
from common.scripts.config import read_yaml_config
from common.scripts.workspace import WORKSPACE_ROOT as ROOT

DATA = ROOT / "data_collection"
MANIFEST = DATA / "data/datasets/wave_greet_beckon_recovery_v2/manifest.jsonl"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_episodes(state, settings, masks):
    pools = {"train": [], "val": []}
    origins = []
    groups = {}
    train_skills = set()
    mean = state["mean_x"].numpy()
    for line in MANIFEST.read_text().splitlines():
        row = json.loads(line)
        split = {"validation": "val"}.get(row["split"], row["split"])
        if split not in pools:
            continue
        meta_path = DATA / row["metadata_path"]
        meta = json.loads(meta_path.read_text())
        if meta["provenance"]["parameters"]["source_metadata"]["recovery"] is not None:
            continue
        if groups.setdefault(row["group_id"], split) != split:
            raise ValueError("Route group crosses training and validation")
        trajectory = DATA / row["trajectory_path"]
        annotations = meta_path.parent.parent / meta["annotations"]["path"]
        for path, expected in [(trajectory, row["trajectory_sha256"]), (annotations, meta["annotations"]["sha256"]), (meta_path, row["metadata_sha256"])]:
            if digest(path) != expected:
                raise ValueError(f"Source changed: {path}")
        schedule = schedule_for(meta["skill_schedule"])
        with np.load(trajectory, allow_pickle=False) as core, np.load(annotations, allow_pickle=False) as extra:
            t = core["time_s"]
            if core["joint_names"].tolist() != state["joint_names"] or not np.allclose(t, extra["time_s"], rtol=0, atol=1e-6):
                raise ValueError("Pairing or joint order differs")
            target = extra["sonic_reference"].astype(np.float32)
            if not np.allclose(target[:, :29], core["reference_joint_pos_rad"], rtol=0, atol=1e-6):
                raise ValueError("Target must be the SONIC command")
            root = np.column_stack([core["measured_root_position_m"], core["measured_root_quat_wxyz"]])
            velocity = np.column_stack([core["measured_root_lin_vel_m_s"], core["measured_root_ang_vel_rad_s"]])
            condition = conditioning_at(t, schedule)
            features, history_start = episode_observations(
                core["measured_joint_pos_rad"], core["measured_joint_vel_rad_s"], root, velocity,
                core["visitor_position_xy_m"][:, 0], t, condition, mean, masks)
            yaw = pelvis_angles(root[:, 3:7])[:, 2]
        frames = np.arange(0, len(t) - KNOTS[-1], settings['sample_stride'])
        take = np.ones(len(frames), dtype=bool)
        biased = np.zeros(len(frames), dtype=bool)
        for change in schedule[1:]:
            when = change["time_s"]
            take &= ~((t[frames] < when) & (t[frames + KNOTS[-1]] >= when))
            biased |= (t[frames] >= when) & (t[frames] < when + 1.4)
        biased &= take
        samples = frames[take]
        if split == "train":
            samples = np.concatenate([samples] + [frames[biased]] * (settings['transition_oversampling'] - 1))
            train_skills.update(np.unique(condition[samples, 0]).astype(int))
        x = features[np.maximum(samples[:, None] + HISTORY, history_start[samples, None])]
        future = samples[:, None] + KNOTS
        y = target[future].copy()
        y[..., 31] = wrap(y[..., 31] - yaw[samples, None])
        pools[split].append((x, y, condition[future]))
        origins.append({**row, "split": split, "annotations_sha256": meta["annotations"]["sha256"]})
    if train_skills != {list(LABELS).index(skill) for skill in masks}:
        raise ValueError("Every advertised skill must have examples in the training split")
    return {key: [torch.from_numpy(np.concatenate(arrays)) for arrays in zip(*pairs)] for key, pairs in pools.items()}, origins


def main(args):
    config = read_yaml_config(args.config)
    settings = config["training"]
    definitions = observation_masks(config["observation_masks"], config.get("observation_version", 1))
    masks = {skill: definitions[skill] for skill in config["skills"]}
    if config["target"] != "sonic_reference" or config["dataset"] != MANIFEST.parent.name:
        raise ValueError("This training run requires the paired dataset and SONIC reference target")
    steps = args.steps if args.steps is not None else settings["steps"]
    seed = args.seed if args.seed is not None else settings["seed"]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    warm = torch.load(args.prior, map_location="cpu", weights_only=True)
    pools, origins = read_episodes(warm, settings, masks)
    print("Paired normal episodes", dict(Counter(r["split"] for r in origins)), flush=True)
    device = torch.device(args.device)
    flow = whole_body_policy(warm).to(device).train()
    arm = IntentArm(warm["initial_pose"][15:29]).to(device)
    if "intent_arm" in warm:
        arm.load_state_dict(warm["intent_arm"])
    optimizer = torch.optim.AdamW([{"params": flow.parameters(), "lr": settings["flow_learning_rate"]},
                                   {"params": arm.parameters(), "lr": settings["arm_learning_rate"]}], weight_decay=0.001)
    mx, sx, my, sy = [warm[k].to(device) for k in ("mean_x", "std_x", "mean_y", "std_y")]
    x, y, c = [a.to(device) for a in pools["train"]]
    vx, vy, vc = [a[::12].to(device) for a in pools["val"]]
    x = (x - mx) / sx
    vx = (vx - mx) / sx
    logs = []
    best = float("inf")
    for step in range(1, steps + 1):
        pick = torch.randint(len(x), (settings['batch_size'],), device=device)
        goal = (y[pick] - my) / sy
        prior = torch.randn_like(goal)
        instant = torch.rand((len(pick), 1), device=device)
        interpolated = prior + instant[..., None] * (goal - prior)
        residual = flow.field(interpolated, instant, flow.encode_context(x[pick])) - (goal - prior)
        arm_error = arm(c[pick]) - y[pick, :, 15:29]
        loss = residual.square().mean() + 12 * arm_error.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(flow.parameters()) + list(arm.parameters()), 1.)
        optimizer.step()
        if step % 100 and step != steps:
            continue
        with torch.no_grad():
            pred = torch.cat([flow.sample(batch) for batch in vx.split(80)]) * sy + my
            pred[..., 15:29] = arm(vc)
            error = (pred - vy).abs()
            score = float(error[..., :29].mean())
            logs.append({"step": step, "joint_mae_rad": score, "arm_mae_rad": float(error[..., 15:29].mean())})
            print(logs[-1], flush=True)
            if score < best:
                best = score
                selected = copy.deepcopy(warm)
                selected["weights"] = {k: v.detach().cpu() for k, v in flow.state_dict().items()}
                selected["intent_arm"] = {k: v.detach().cpu() for k, v in arm.state_dict().items()}
                selected["architecture"]["arm_branch"] = "intent_arm"
                selected["conditioning_version"] = 2
                selected["masked_policy"] = {"version": 2, "masks": masks, "target": "sonic_reference",
                                             "dataset_sha256": digest(MANIFEST), "prior_sha256": digest(args.prior), "step": step,
                                             "heading_rate_deg_s": config["runtime"]["heading_rate_deg_s"], "seed": seed}
                torch.save(selected, output / "checkpoint.partial")
                (output / "checkpoint.partial").replace(output / "checkpoint.pt")
    (output / "training.json").write_text(json.dumps({"validation": logs, "episodes": origins,
        "steps": steps, "seed": seed, "mask": masks, "target": "sonic_reference",
        "dataset_sha256": digest(MANIFEST), "pretrained_sha256": digest(args.prior)}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", type=Path, default=ROOT / "motion_models/config/config.yaml")
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int)
    main(p.parse_args())
