"""Replay a named G1 trajectory at native rate and score the generated poses."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from common.scripts.json_files import read_json, write_json
from evaluation.scripts.inspect_trial import wave_scores
from evaluation.scripts.visitor_tracking_metrics import draw_compass, tracking
from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene


def validate(data):
    times = data["time_s"]
    names = data["joint_names"]
    root = data["root_pose_wxyz_m"]
    joints = data["joint_pos_rad"]
    if times.ndim != 1 or len(times) < 3 or not np.isfinite(times).all():
        raise ValueError("Need at least three finite timestamps")
    dt = np.diff(times)
    if dt.min() <= 0 or not np.allclose(dt, dt[0], atol=1e-6):
        raise ValueError("Expected uniformly increasing timestamps")
    if len(set(names)) != 29 or names.shape != (29,) or joints.shape != (len(times), 29):
        raise ValueError("Expected 29 distinct named G1 joints")
    if root.shape != (len(times), 7) or not np.isfinite(joints).all() or not np.isfinite(root).all():
        raise ValueError("Invalid poses")
    if not np.allclose(np.linalg.norm(root[:, 3:], axis=1), 1, atol=1e-4):
        raise ValueError("Expected unit root quaternions")


def yaw(rotation):
    return np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))


def snapshot(renderer):
    pelvis, base = renderer.body_pose("pelvis")
    torso, rotation = renderer.body_pose("torso_link")
    wrist, _ = renderer.body_pose("right_wrist_yaw_link")
    shoulder, _ = renderer.body_pose("right_shoulder_pitch_link")
    left_wrist, _ = renderer.body_pose("left_wrist_yaw_link")
    left_shoulder, _ = renderer.body_pose("left_shoulder_pitch_link")
    return dict(left_wrist_torso_m=rotation.T @ (left_wrist - torso),
                left_wrist_above_shoulder_m=left_wrist[2] - left_shoulder[2],
                root_m=pelvis, pelvis_deg=yaw(base), torso_deg=yaw(rotation),
                torso_roll_deg=np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2])),
                torso_pitch_deg=np.degrees(np.arcsin(np.clip(-rotation[2, 0], -1, 1))),
                right_wrist_torso_m=rotation.T @ (wrist - torso),
                wrist_above_shoulder_m=wrist[2] - shoulder[2],
                ankle_m=np.stack([renderer.body_pose(side + "_ankle_roll_link")[0]
                                  for side in ("left", "right")]))


def score(times, frames, target):
    root = frames["root_m"][:, :2]
    side = frames["right_wrist_torso_m"][:, 1]
    height = frames["wrist_above_shoulder_m"]
    # Mirror lateral coordinates so peaks have the same anatomical direction.
    left_side = -frames["left_wrist_torso_m"][:, 1]
    left_height = frames["left_wrist_above_shoulder_m"]
    result = dict(left_wave=wave_scores(times, left_side, left_height),
                  max_drift_m=float(np.linalg.norm(root - root[0], axis=1).max()),
                  wave=wave_scores(times, side, height))
    for key in ("pelvis_deg", "torso_deg"):
        angles = frames[key]
        result[key] = dict(initial=float(angles[0]), final=float(angles[-1]),
                           change=float(np.rad2deg(np.unwrap(np.deg2rad(angles)))[-1] - angles[0]))
        if target is not None:
            error = np.abs((angles - target + 180) % 360 - 180)
            result[key].update(final_error=float(error[-1]), mae=float(error.mean()))
    if target is not None:
        moving = np.flatnonzero(np.abs(np.diff(target)) > 1e-6)
        if len(moving) >= 2:
            window = slice(moving[0], moving[-1] + 2)
            result["commanded_turn_wave"] = wave_scores(times[window], side[window], height[window])
            result["commanded_turn_left_wave"] = wave_scores(
                times[window], left_side[window], left_height[window]
            )
    return result


def replay(path, out):
    with np.load(path, allow_pickle=False) as data:
        validate(data)
        times = data["time_s"]
        scene = ReplayScene("execution_backend/sim/scenes/g1_visitor.xml")
        poses = scene.joint_trajectory_to_qpos(
            data["root_pose_wxyz_m"], data["joint_names"], data["joint_pos_rad"]
        )
    constraints = path.with_name("constraints.json")
    target = None
    visitor = None
    if constraints.exists():
        schedule = read_json(constraints, reject_nonfinite=True)
        target = np.asarray(schedule["heading_deg"])
        if target.shape != times.shape or not np.allclose(schedule["time_s"], times):
            raise ValueError("Heading schedule does not match trajectory")
        if "visitor_xy_m" in schedule:
            visitor = np.asarray(schedule["visitor_xy_m"], dtype=float)
            if visitor.shape != (len(times), 2) or not np.isfinite(visitor).all():
                raise ValueError("Expected a finite visitor XY pair per frame")
    render_poses(scene, poses, times, target, visitor, out)


def render_poses(scene, poses, times, target, visitor, out):
    """Render and score either generated poses or recorded simulation qpos."""
    out.mkdir(parents=True, exist_ok=False)
    front = CameraView([0, 0, .74], 158, -8, 2.3)
    top = CameraView([0, 0, .8], 0, -89, 2.6)
    if visitor is not None:
        top = CameraView([1, 0, .7], 0, -89, 5.6)
    writer = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             1 / (times[1] - times[0]), (1280, 512))
    if not writer.isOpened():
        raise RuntimeError("Cannot open preview.mp4")
    rows = []
    try:
        with scene.open_renderer(width=640, height=448) as renderer:
            for i, pose in enumerate(poses):
                renderer.set_pose(pose, (50., 50., 0.))
                row = snapshot(renderer)
                rows.append(row)
                # Keep the visitor out of the close-up to avoid occluding the hands.
                closeup = renderer.render(front)
                if visitor is not None:
                    x, y = visitor[i]
                    renderer.set_pose(pose, (x, y, np.arctan2(-y, -x)))
                overhead = renderer.render(top)
                if visitor is not None:
                    draw_compass(overhead, target[i], row["torso_deg"])
                image = np.hstack([closeup, overhead])
                frame = cv2.copyMakeBorder(image, 64, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 27, 40))
                label = f"{times[i]:.2f} s     Pelvis {row['pelvis_deg']:+.1f} deg     Torso {row['torso_deg']:+.1f} deg"
                if target is not None:
                    label += f"     Target {target[i]:+.1f} deg"
                cv2.putText(frame, label, (24, 41), cv2.FONT_HERSHEY_SIMPLEX, .8,
                            (240, 248, 255), 2, cv2.LINE_AA)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    frames = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    metrics = score(times, frames, target)
    if visitor is not None:
        metrics["visitor"] = tracking(times, frames, visitor)
        frames.update(visitor_xy_m=visitor, target_deg=target)
    np.savez_compressed(out / "kinematics.npz", time_s=times, **frames)
    write_json(out / "metrics.json", metrics, indent=2)
    print(out)
    return frames, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.trajectory, args.output)
