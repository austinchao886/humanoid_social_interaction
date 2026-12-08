"""Check range invariance and bearing sensitivity on complete validation episodes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from execution_backend.sim.scripts.g1_simulation import read_joint_layout
from motion_models.scripts.masked_flow import pelvis_angles
from motion_models.scripts.masked_inference import MaskedReferencePolicy
from common.scripts.workspace import WORKSPACE_ROOT as ROOT

DATA = ROOT / "data_collection"


def max_delta(left, right):
    difference = np.abs(left - right)
    if not np.isfinite(difference).all():
        raise ValueError("Non-finite prediction difference")
    return float(difference.max())


def paired_episode(row, checkpoint):
    schedule = json.loads((DATA / row["metadata_path"]).read_text())["skill_schedule"]
    with np.load(DATA / row["trajectory_path"], allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}

    names, limits = read_joint_layout(ROOT)
    if names != data["joint_names"].tolist():
        raise ValueError(f"Unexpected joint order in {row['episode_id']}")
    root = np.column_stack((data["measured_root_position_m"], data["measured_root_quat_wxyz"]))
    rates = np.column_stack((data["measured_root_lin_vel_m_s"], data["measured_root_ang_vel_rad_s"]))
    policies = [
        MaskedReferencePolicy(checkpoint, names, limits, schedule[0]["skill_id"])
        for _ in range(3)
    ]
    for policy in policies:
        for tick in range(policy.warmup_ticks):
            policy.warmup(tick, root[0], data["measured_joint_pos_rad"][0])

    rng = np.random.default_rng(26)
    angle = np.deg2rad(35)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    hidden_delta = 0.
    hidden_plan_delta = 0.
    bearing_effect = 0.
    for frame, seconds in enumerate(data["time_s"]):
        skill = next(s["skill_id"] for s in reversed(schedule) if s["start_s"] <= seconds + 1e-8)
        origin = root[frame, :2]
        visitor = data["visitor_position_xy_m"][frame, 0].astype(float)
        offset = visitor - origin
        positions = (visitor, origin + rng.uniform(.35, 3.) * offset, origin + rotation @ offset)
        references = []
        for policy, position in zip(policies, positions):
            reference = policy.step(
                skill=skill,
                joints=data["measured_joint_pos_rad"][frame],
                joint_velocities=data["measured_joint_vel_rad_s"][frame],
                root_pose=root[frame],
                root_velocity=rates[frame],
                visitor_xy=position,
                torso_yaw=float(pelvis_angles(root[frame, 3:])[2]),
            )
            references.append(reference)
        base, scaled, rotated = references
        hidden_delta = max(hidden_delta, max_delta(base.pose, scaled.pose))
        bearing_effect = max(bearing_effect, max_delta(base.pose, rotated.pose))
        if base.start_frame != scaled.start_frame or (base.future_pose is None) != (scaled.future_pose is None):
            raise ValueError("Range perturbation changed reference timing")
        if base.future_pose is not None:
            hidden_plan_delta = max(hidden_plan_delta, max_delta(base.future_pose, scaled.future_pose))
    return {
        "episode": row["episode_id"],
        "skills": [phase["skill_id"] for phase in schedule],
        "frames": len(root),
        "max_hidden_delta_rad": hidden_delta,
        "max_hidden_plan_delta_rad": hidden_plan_delta,
        "max_visible_bearing_delta_rad": bearing_effect,
    }


def main(args):
    torch.set_num_threads(1)
    lines = (DATA / "data/datasets/wave_greet_beckon_recovery_v2/manifest.jsonl").read_text().splitlines()
    selected = {}
    for line in lines:
        row = json.loads(line)
        if row["split"] not in ("validation", "val"):
            continue
        meta = json.loads((DATA / row["metadata_path"]).read_text())
        if meta["provenance"]["parameters"]["source_metadata"]["recovery"] is None:
            key = tuple(s["skill_id"] for s in meta["skill_schedule"])
            selected.setdefault(key, row)
    results = [paired_episode(row, args.checkpoint) for row in selected.values()]
    ok = len(results) == 4 and all(
        result["max_hidden_delta_rad"] <= 2e-5
        and result["max_hidden_plan_delta_rad"] <= 2e-5
        and result["max_visible_bearing_delta_rad"] > .03
        for result in results
    )
    args.output.write_text(json.dumps({"passed": ok, "tolerance_rad": 2e-5, "paired_tests": results}, indent=2))
    if not ok:
        raise SystemExit("Mask or bearing positive control failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    main(p.parse_args())
