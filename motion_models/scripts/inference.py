"""Inspect one offline prediction from a checkpoint and a core episode file."""

import argparse
from pathlib import Path

from execution_backend.sim.scripts.python_env import use_sonic_python

if __name__ == "__main__":
    use_sonic_python("motion_models.scripts.inference")

import numpy as np

import torch

from motion_models.scripts.model import load_policy
from motion_models.scripts.observations import model_inputs, normalize_inputs, observation_frames, wrap_angle


@torch.inference_mode()
def predict_reference(policy, observations, frame, skill_id):
    """Return future [29 joint angles, pelvis roll/pitch/yaw] rows at 50 Hz."""
    model, state = policy
    config = state["config"]
    if list(observations["joint_names"]) != state["joint_names"]:
        raise ValueError("Observation joint order differs from training")
    if not 0 <= frame < len(observations["measured_joint_pos_rad"]):
        raise ValueError("Requested frame is outside the episode")
    # Build features only from the causal history required for this prediction.
    start = max(0, frame - (config["history_frames"] - 1) * config["history_stride"])
    visible = set(config["observation_masks"][skill_id])
    keys = ["measured_joint_pos_rad", "measured_joint_vel_rad_s", "measured_root_quat_wxyz"]
    if visible.intersection({"visitor_bearing", "visitor_distance"}):
        keys.extend(["measured_root_position_m", "visitor_position_xy_m"])
    if "visitor_facing" in visible:
        keys.append("visitor_yaw_rad")
    if "visitor_velocity" in visible:
        keys.append("visitor_velocity_xy_m_s")
    history = {key: observations[key][start:frame + 1] for key in keys}
    features, anchor = observation_frames(history, visible)
    inputs = model_inputs(features, np.array([frame - start]), [config["skills"].index(skill_id)], config)
    scaled = normalize_inputs(torch.from_numpy(inputs), state["input_mean"], state["input_scale"], config)
    delta = (model(scaled)[0] * state["target_scale"] + state["target_mean"]).numpy()
    reference = delta + anchor[-1]
    reference[:, 29:] = wrap_angle(reference[:, 29:])
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--skill", choices=("wave_greet", "beckon"), required=True)
    parser.add_argument("--output", type=Path, help="Save a new NPZ with the timestamped prediction")
    args = parser.parse_args()
    with np.load(args.episode, allow_pickle=False) as observations:
        reference = predict_reference(load_policy(args.checkpoint), observations, args.frame, args.skill)
        joint_names = observations["joint_names"]
        start_time = observations["time_s"][args.frame]
    if not np.isfinite(reference).all():
        raise ValueError("Prediction contains nonfinite angles")
    print(f"{args.skill} after frame {args.frame}: {len(reference)} future frames at 50 Hz")
    print("First predicted frame [29 joint angles, pelvis roll/pitch/yaw], radians:")
    print(reference[0])
    if args.output is not None:
        times = start_time + np.arange(1, len(reference) + 1) / 50
        with args.output.open("xb") as target:
            np.savez_compressed(target, sonic_reference=reference, time_s=times, joint_names=joint_names,
                                skill_id=args.skill, episode=args.episode.stem, frame=args.frame)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
