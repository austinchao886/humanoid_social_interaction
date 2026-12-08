"""Measure forward gait imitation on the first three seconds of one training demonstration."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from motion_models.scripts.flow_network import whole_body_policy
from motion_models.scripts.masked_flow import (
    HISTORY,
    KNOTS,
    conditioning_at,
    episode_observations,
    schedule_for,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = Path("data_collection/data/processed/approach_visitor/approach_visitor_v1")
    row = json.loads((folder / "manifest.jsonl").read_text())
    meta = json.loads((folder / row["metadata_path"]).read_text())
    path = folder / row["trajectory_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["trajectory_sha256"]:
        raise ValueError("Trajectory checksum differs from the source manifest")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with np.load(path) as episode:
        times = episode["time_s"]
        elapsed = times - times[0]
        samples = np.flatnonzero(elapsed < 3)[::5]
        root = np.column_stack(
            (episode["measured_root_position_m"], episode["measured_root_quat_wxyz"])
        )
        velocity = np.column_stack(
            (episode["measured_root_lin_vel_m_s"], episode["measured_root_ang_vel_rad_s"])
        )
        visitor = episode["visitor_position_xy_m"][:, 0]
        masks = state["masked_policy"]["masks"]
        observations, start = episode_observations(
            episode["measured_joint_pos_rad"],
            episode["measured_joint_vel_rad_s"],
            root,
            velocity,
            visitor,
            times,
            conditioning_at(times, schedule_for(meta["skill_schedule"])),
            state["mean_x"].numpy(),
            masks,
        )
        history = torch.tensor(
            observations[np.maximum(samples[:, None] + HISTORY, start[samples, None])]
        )
        with torch.inference_mode():
            network = whole_body_policy(state)
            prediction = (
                network.sample((history - state["mean_x"]) / state["std_x"]) * state["std_y"]
                + state["mean_y"]
            )
        target = episode["reference_joint_pos_rad"][samples[:, None] + KNOTS]
        prediction = prediction.numpy()
        names = episode["joint_names"].tolist()
        if names != state["joint_names"]:
            raise ValueError("Checkpoint joint order differs from the demonstration")
        left, right = (names.index(side + "_hip_pitch_joint") for side in ("left", "right"))
        leg_names = [
            side + "_" + joint + "_joint"
            for side in ("left", "right")
            for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
        legs = [names.index(name) for name in leg_names]
        distance = np.linalg.norm(visitor - root[:, :2], axis=1)
        metrics = dict(
            teacher_first_in_band_s=float(
                elapsed[np.flatnonzero(np.abs(distance - 0.9) <= 0.1)[0]]
            ),
            teacher_distance_7s=float(distance[np.argmin(np.abs(elapsed - 7))]),
            teacher_hip_pitch_range_rad=float(
                np.ptp(target[..., left] - target[..., right], axis=1).mean()
            ),
            model_hip_pitch_range_rad=float(
                np.ptp(prediction[..., left] - prediction[..., right], axis=1).mean()
            ),
            leg_mae_rad=float(np.abs(prediction[..., legs] - target[..., legs]).mean()),
            windows=len(samples),
            mask=masks,
            std_xy=state["std_x"][67:69].tolist(),
        )
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
