"""Produce a named G1 trajectory without starting a controller."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import yaml

from common.scripts.config import read_yaml_config
from common.scripts.json_files import write_json
from common.scripts.workspace import WORKSPACE_ROOT
from motion_models.scripts.ardy_constraints import fixed_root_conditions, heading_targets, visitor_targets

FPS = 25


def trajectory(qpos, names, times):
    if qpos.shape != (len(times), 36) or len(names) != 29 or len(set(names)) != 29:
        raise ValueError("Expected a G1 floating base and 29 distinct joints")
    if not np.isfinite(qpos).all() or not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1, atol=1e-4):
        raise ValueError("Invalid pose or root quaternion")
    return dict(time_s=times, root_pose_wxyz_m=qpos[:, :7], joint_names=np.asarray(names),
                joint_pos_rad=qpos[:, 7:], joint_vel_rad_s=np.gradient(qpos[:, 7:], times, axis=0))


def generate(model, settings, times, degrees, observe=None):
    import torch
    from ardy.exports.mujoco import MujocoQposConverter

    converter = MujocoQposConverter(model.skeleton)
    # The pinned upstream converter exposes its XML order only on this attribute.
    names = [name.removesuffix("_skel") + "_joint"
             for name in converter._mujoco_joint_including_root_list[1:]]
    torch.manual_seed(settings["seed"])
    with torch.inference_mode():
        if observe is not None:
            from motion_models.scripts.ardy_online import generate_online

            qpos, updates = generate_online(
                model, converter, settings["prompt"], settings["denoising_steps"],
                settings["guidance"], len(times), settings["online_stride_frames"], observe,
                predict_velocity=settings.get("predict_velocity", False),
                velocity_scale=settings.get("velocity_scale", 1.0),
            )
            return trajectory(qpos, names, times), updates
        observed, mask = (None, None) if degrees is None else fixed_root_conditions(model, degrees)
        motion = model(
            texts=[settings["prompt"]], num_frames=len(times),
            num_denoising_steps=settings["denoising_steps"],
            pad_mask=torch.ones(1, len(times), dtype=torch.bool, device=model.device),
            first_heading_angle=torch.tensor([0.0 if degrees is None else np.deg2rad(degrees[0])], device=model.device,
                                             dtype=torch.float32),
            motion_mask=mask, observed_motion=observed, cfg_weight=tuple(settings["guidance"]),
        )
        decoded = model.motion_rep.inverse(motion, is_normalized=True)
        qpos = converter.dict_to_qpos(decoded, device=model.device)[0]
    return trajectory(qpos, names, times), None


def run_case(model, settings, out):
    times = np.arange(round(settings["duration_s"] * FPS)) / FPS
    if len(times) < 2 or not settings["prompt"].strip():
        raise ValueError("Provide at least two frames and a text prompt")
    schedule = settings.get("fixed_root_heading")
    visitor = settings.get("visitor_xy_m")
    visitor_xy = None
    if visitor is not None:
        if schedule is not None:
            raise ValueError("Choose visitor tracking or an explicit heading schedule")
        visitor_xy, degrees = visitor_targets(times, visitor)
    else:
        degrees = None if schedule is None else heading_targets(times, schedule)
    online = "online_stride_frames" in settings
    if "predict_velocity" in settings and (not online or type(settings["predict_velocity"]) is not bool):
        raise ValueError("predict_velocity requires online tracking and a boolean value")
    if "velocity_scale" in settings:
        from motion_models.scripts.ardy_online import validate_scale

        validate_scale(settings["velocity_scale"], settings.get("predict_velocity", False))
    if online and visitor_xy is None:
        raise ValueError("Online tracking requires visitor_xy_m")
    out.mkdir(parents=True, exist_ok=False)
    observe = visitor_xy.__getitem__ if online else None
    arrays, updates = generate(model, settings, times, None if online else degrees, observe=observe)
    if online:
        write_json(out / "updates.json", updates, indent=2)
    np.savez_compressed(out / "motion.npz", **arrays)
    (out / "resolved_config.yaml").write_text(yaml.safe_dump(settings))
    if degrees is not None:
        conditions = dict(time_s=times.tolist(), heading_deg=degrees.tolist(), root_xy_m=[0, 0])
        if visitor_xy is not None:
            conditions["visitor_xy_m"] = visitor_xy.tolist()
        write_json(out / "constraints.json", conditions)
    upstream = WORKSPACE_ROOT / "third_party/ardy"
    revision = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True)
    write_json(out / "model_manifest.json", dict(checkpoint=settings["checkpoint"], fps=FPS,
                                                 upstream=revision.strip(), seed=settings["seed"]))
    print(out / "motion.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [read_yaml_config(path) for path in args.config]
    checkpoint = cases[0]["checkpoint"]
    if checkpoint not in {f"ARDY-G1-RP-25FPS-Horizon{h}" for h in (8, 52)}:
        parser.error("Select a supported G1 checkpoint")
    if any(case["checkpoint"] != checkpoint for case in cases):
        parser.error("All cases must share one checkpoint")
    from ardy.model.load_model import load_model

    model = load_model(checkpoint, device="cuda")
    for path, case in zip(args.config, cases):
        out = args.output if len(cases) == 1 else args.output / path.stem
        run_case(model, case, out)


if __name__ == "__main__":
    main()
