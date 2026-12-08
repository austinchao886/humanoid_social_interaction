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
from motion_models.scripts.window_sampling import WindowSampler, sampling_stride, window_groups
from common.scripts.json_files import read_json, write_json
from common.scripts.config import read_yaml_config
from common.scripts.workspace import WORKSPACE_ROOT as ROOT

DATA = ROOT / "data_collection"



def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_episodes(state, settings, masks, manifest, train_groups=None):
    pools = {"train": [], "val": []}
    origins = []
    groups = {}
    train_skills = set()
    mean = state["mean_x"].numpy()
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        split = {"validation": "val"}.get(row["split"], row["split"])
        if split not in pools:
            continue
        meta_path = DATA / row["metadata_path"]
        meta = read_json(meta_path)
        if meta["provenance"]["parameters"].get("source_metadata", {}).get("recovery") is not None:
            continue
        if groups.setdefault(row["group_id"], split) != split:
            raise ValueError("Route group crosses training and validation")
        trajectory = DATA / row["trajectory_path"]
        for path, expected in [(trajectory, row["trajectory_sha256"]), (meta_path, row["metadata_sha256"])]:
            if digest(path) != expected:
                raise ValueError(f"Source changed: {path}")
        schedule = schedule_for(meta["skill_schedule"])
        with np.load(trajectory, allow_pickle=False) as core:
            t = core["time_s"]
            if core["joint_names"].tolist() != state["joint_names"]:
                raise ValueError("Joint order differs from checkpoint")
            if "annotations" in meta:
                annotations = meta_path.parent.parent / meta["annotations"]["path"]
                if digest(annotations) != meta["annotations"]["sha256"]:
                    raise ValueError(f"Source changed: {annotations}")
                with np.load(annotations, allow_pickle=False) as extra:
                    if not np.allclose(t, extra["time_s"], rtol=0, atol=1e-6):
                        raise ValueError("Annotation timestamps differ")
                    target = extra["sonic_reference"].astype(np.float32)
                if not np.allclose(target[:, :29], core["reference_joint_pos_rad"], rtol=0, atol=1e-6):
                    raise ValueError("Target must be the SONIC command")
            else:
                if row["skill_ids"] != ["approach_visitor"]:
                    raise ValueError("Expected a paired approach collection with native SONIC targets")
                target = np.column_stack((core["reference_joint_pos_rad"],
                                          pelvis_angles(core["reference_root_quat_wxyz"]))).astype(np.float32)
            root = np.column_stack([core["measured_root_position_m"], core["measured_root_quat_wxyz"]])
            velocity = np.column_stack([core["measured_root_lin_vel_m_s"], core["measured_root_ang_vel_rad_s"]])
            condition = conditioning_at(t, schedule)
            features, history_start = episode_observations(
                core["measured_joint_pos_rad"], core["measured_joint_vel_rad_s"], root, velocity,
                core["visitor_position_xy_m"][:, 0], t, condition, mean, masks)
            yaw = pelvis_angles(root[:, 3:7])[:, 2]
        collection = row["collection_id"]
        stride = sampling_stride(settings, collection, split)
        frames = np.arange(0, len(t) - KNOTS[-1], stride)
        take = np.ones(len(frames), dtype=bool)
        biased = np.zeros(len(frames), dtype=bool)
        for change in schedule[1:]:
            when = change["time_s"]
            take &= ~((t[frames] < when) & (t[frames + KNOTS[-1]] >= when))
            biased |= (t[frames] >= when) & (t[frames] < when + 1.4)
        params = meta["provenance"]["parameters"]
        if "takeover" in params.get("scenario", {}):
            first_teacher = params["behavior"]["first_teacher_frame"]
            if not 0 < first_teacher < len(t):
                raise ValueError("Takeover episode has an invalid expert boundary")
            # Context can precede the switch. Every supervised future knot must be an expert target.
            take &= frames + KNOTS[0] >= first_teacher
        interval = settings.get("label_intervals_s", {}).get(row["collection_id"])
        if interval is not None:
            begin, end = interval
            if not 0 <= begin < end:
                raise ValueError("Invalid target time interval")
            take &= (t[frames + KNOTS[0]] >= begin) & (t[frames + KNOTS[-1]] <= end)
            if not np.any(take):
                raise ValueError("No complete supervised windows within target interval")
        biased &= take
        samples = frames[take]
        if split == "train":
            samples = np.concatenate([samples] + [frames[biased]] * (settings['transition_oversampling'] - 1))
            train_skills.update(np.unique(condition[samples, 0]).astype(int))
        x = features[np.maximum(samples[:, None] + HISTORY, history_start[samples, None])]
        future = samples[:, None] + KNOTS
        y = target[future].copy()
        y[..., 31] = wrap(y[..., 31] - yaw[samples, None])
        batch = x, y, condition[future]
        augmentation = settings.get("slow_start_histories", {}).get(row["collection_id"])
        if augmentation and split == "train":
            from motion_models.scripts.slow_start import slow_start_windows
            if row["skill_ids"] != ["approach_visitor"] or "takeover" in params.get("scenario", {}):
                raise ValueError("Slow-start augmentation requires a native approach demonstration")
            batch = slow_start_windows(*batch, t[samples], features[0], augmentation)
        if train_groups is not None and split == "train":
            train_groups.append(window_groups(batch[2], t[samples], collection,
                                              settings.get("takeover_groups", {}), augmentation))
        pools[split].append(batch)
        origin = {**row, "split": split}
        if "annotations" in meta:
            origin["annotations_sha256"] = meta["annotations"]["sha256"]
        origins.append(origin)
    if train_skills != {list(LABELS).index(skill) for skill in masks}:
        raise ValueError("Every advertised skill must have examples in the training split")
    return {key: [torch.from_numpy(np.concatenate(arrays)) for arrays in zip(*pairs)] for key, pairs in pools.items()}, origins


def main(args):
    config = read_yaml_config(args.config)
    if args.profile:
        config.update(config["profiles"][args.profile])
    manifest = DATA / "data/datasets" / config["dataset"] / "manifest.jsonl"
    settings = config["training"]
    definitions = observation_masks(config["observation_masks"], config.get("observation_version", 1))
    masks = {skill: definitions[skill] for skill in config["skills"]}
    if config["target"] != "sonic_reference":
        raise ValueError("This training run requires the paired dataset and SONIC reference target")
    steps = args.steps if args.steps is not None else settings["steps"]
    seed = args.seed if args.seed is not None else settings["seed"]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    warm = torch.load(args.prior, map_location="cpu", weights_only=True)
    slots = settings.get("batch_slots")
    groups = [] if slots is not None else None
    pools, origins = read_episodes(warm, settings, masks, manifest, groups)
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
    balanced = config.get("balance_skill_samples", False)
    approach_id = list(LABELS).index("approach_visitor")
    train_ids = c[:, 0, 0].long()
    skill_pools = [torch.where(train_ids == list(LABELS).index(skill))[0] for skill in masks]
    val_ids = vc[:, 0, 0].long()
    if balanced and any(not (val_ids == list(LABELS).index(skill)).any() for skill in masks):
        raise ValueError("Balanced checkpoint selection needs each skill in validation")
    sampler = None
    sampling = {}
    if slots is not None:
        labels = np.concatenate(groups)
        if len(labels) != len(x):
            raise ValueError("Expected a sampling group for each training window")
        sampler = WindowSampler(labels, slots, settings["batch_size"], device)
        sampling = {"pool_sizes": {k: len(v) for k, v in sampler.pools.items()}, "batch_slots": slots}
        print("Window sampling", sampling, flush=True)
    logs = []
    best = float("inf")
    for step in range(1, steps + 1):
        if sampler is not None:
            pick = sampler.draw()
        elif balanced:
            block = settings["batch_size"] // len(skill_pools)
            picks = []
            for index, pool in enumerate(skill_pools):
                size = block + int(index < settings["batch_size"] % len(skill_pools))
                picks.append(pool[torch.randint(len(pool), (size,), device=device)])
            pick = torch.cat(picks)
        else:
            pick = torch.randint(len(x), (settings['batch_size'],), device=device)
        goal = (y[pick] - my) / sy
        prior = torch.randn_like(goal)
        instant = torch.rand((len(pick), 1), device=device)
        interpolated = prior + instant[..., None] * (goal - prior)
        residual = flow.field(interpolated, instant, flow.encode_context(x[pick])) - (goal - prior)
        gestures = c[pick, 0, 0] != approach_id
        arm_error = arm(c[pick][gestures]) - y[pick][gestures, :, 15:29]
        loss = residual.square().mean() + 12 * arm_error.square().sum() / max(arm_error.numel(), 1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(flow.parameters()) + list(arm.parameters()), 1.)
        optimizer.step()
        if step % 100 and step != steps:
            continue
        with torch.no_grad():
            pred = torch.cat([flow.sample(batch) for batch in vx.split(80)]) * sy + my
            gestures = vc[:, 0, 0] != approach_id
            pred[gestures, :, 15:29] = arm(vc[gestures])
            error = (pred - vy).abs()
            score = float(error[..., :29].mean())
            per_skill = {skill: float(error[val_ids == list(LABELS).index(skill), :, :29].mean())
                         for skill in masks if (val_ids == list(LABELS).index(skill)).any()}
            if balanced:
                score = sum(per_skill.values()) / len(per_skill)
            logs.append({"step": step, "joint_mae_rad": float(error[..., :29].mean()),
                         "selection_score_rad": score, "per_skill_joint_mae_rad": per_skill,
                         "arm_mae_rad": float(error[..., 15:29].mean())})
            print(logs[-1], flush=True)
            final_requested = getattr(args, "save_final", False) and step == steps
            if score < best or final_requested:
                selected = copy.deepcopy(warm)
                selected["weights"] = {k: v.detach().cpu() for k, v in flow.state_dict().items()}
                selected["intent_arm"] = {k: v.detach().cpu() for k, v in arm.state_dict().items()}
                selected["architecture"]["arm_branch"] = "intent_arm"
                selected["conditioning_version"] = 2
                selected["masked_policy"] = {"version": 2, "masks": masks, "target": "sonic_reference",
                                             "dataset_sha256": digest(manifest), "prior_sha256": digest(args.prior), "step": step,
                                             "heading_rate_deg_s": config["runtime"]["heading_rate_deg_s"], "seed": seed}
                if score < best:
                    best = score
                    torch.save(selected, output / "checkpoint.partial")
                    (output / "checkpoint.partial").replace(output / "checkpoint.pt")
                if final_requested:
                    selected["masked_policy"]["selection"] = "fixed_training_horizon"
                    torch.save(selected, output / "final.partial")
                    (output / "final.partial").replace(output / "final.pt")
    write_json(output / "training.json", {"validation": logs, "episodes": origins, **sampling,
        "steps": steps, "seed": seed, "mask": masks, "target": "sonic_reference",
        "dataset_sha256": digest(manifest), "pretrained_sha256": digest(args.prior)}, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", type=Path, default=ROOT / "motion_models/config/config.yaml")
    p.add_argument("--profile", choices=["approach_pilot", "approach_takeover", "approach_left_brake"])
    p.add_argument("--save-final", action="store_true", help="Also retain the fixed-horizon checkpoint")
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int)
    main(p.parse_args())
