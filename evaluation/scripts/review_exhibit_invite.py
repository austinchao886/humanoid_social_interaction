"""Measure exhibit invitation steps and render measured full-body and foot views."""

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from common.scripts.json_files import read_json, write_json
from common.scripts.workspace import WORKSPACE_ROOT
from evaluation.scripts.poster_visit import POSTER_SCENES, invitation_review_side
from evaluation.scripts.video_recording import VIDEO_FPS, load_recording, video_indices
from execution_backend.sim.scripts.scene_renderer import CameraView


def angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))


def measure(folder, side, scene, *, override_side=None):
    model = mujoco.MjModel.from_xml_path(str(WORKSPACE_ROOT / scene))
    data = mujoco.MjData(model)
    sides = ["left", "right"]
    ankles = [model.body(s + "_ankle_roll_link").id for s in sides]
    floor = model.geom("floor").id
    with np.load(folder / "footfall_trace.npz") as trace:
        t, poses, yaws, visits = (trace[k] for k in ("time_s", "qpos", "torso_yaw", "contact"))
    feet = np.empty((len(t), 2, 3))
    sole_yaw = np.empty((len(t), 2))
    contacts = np.zeros((len(t), 2), dtype=bool)
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        feet[i] = data.xpos[ankles]
        sole_yaw[i] = np.arctan2(data.xmat[ankles, 3], data.xmat[ankles, 0])
        for c in data.contact:
            if floor in (c.geom1, c.geom2):
                body = model.geom_bodyid[c.geom2 if c.geom1 == floor else c.geom1]
                if body in ankles:
                    contacts[i, ankles.index(body)] = True
    tail = t >= t[-1] - .5
    entry = t <= .40
    delta = feet - feet[entry].mean(axis=0)
    yaw = np.unwrap(yaws)
    turn_deg = float(np.degrees(yaw[tail].mean() - yaw[entry].mean()))
    side = override_side or invitation_review_side(scene, side, turn_deg)
    swing = sides.index(side)
    pivot = 1 - swing
    forward = np.array([np.cos(yaw[entry].mean()), np.sin(yaw[entry].mean())])
    air = ~contacts[:, swing]
    airborne_runs = np.flatnonzero(np.diff(np.r_[False, air, False])).reshape(-1, 2)
    dt = np.median(np.diff(t))
    significant = [(round(float(t[i]), 3), round(float((j - i) * dt), 3)) for i, j in airborne_runs if (j - i) * dt >= .04]
    sole_yaw = np.unwrap(sole_yaw[:, pivot])
    visitor_side = sides[pivot]
    if scene in POSTER_SCENES:
        exhibit = data.site("poster_target").xpos.copy()
    else:
        exhibit = data.body("invite_exhibit").xpos.copy() + [0, 0, .89]
    delta_xy = exhibit[:2] - poses[entry, :2].mean(axis=0)
    bearing = np.arctan2(delta_xy[1], delta_xy[0]) - yaw[entry].mean()
    initial_bearing_deg = float(np.degrees(np.arctan2(np.sin(bearing), np.cos(bearing))))
    arms = {}
    for arm in (side, visitor_side):
        shoulder = data.body(arm + "_shoulder_pitch_link").xpos
        elbow = data.body(arm + "_elbow_link").xpos
        wrist = data.body(arm + "_wrist_yaw_link").xpos
        arms[arm] = dict(shoulder_wrist_m=float(np.linalg.norm(wrist - shoulder)),
                         elbow_open_deg=float(angle(shoulder - elbow, wrist - elbow)),
                         shoulder_wrist_to_exhibit_deg=float(angle(wrist - shoulder, exhibit - shoulder)),
                         forearm_to_exhibit_deg=float(angle(wrist - elbow, exhibit - elbow)))
    metrics = dict(pivot=sides[pivot], rear_foot=side, physics_samples=len(t),
                   initial_exhibit_bearing_deg=initial_bearing_deg,
                   entry_torso_yaw_deg=float(np.degrees(yaw[entry].mean())),
                   turn_deg=turn_deg,
                   pivot_max_travel_cm=float(100 * np.linalg.norm(delta[:, pivot, :2], axis=1).max()),
                   pivot_support_fraction=float(contacts[:, pivot].mean()),
                   pivot_foot_turn_deg=float(np.degrees(sole_yaw[tail].mean() - sole_yaw[entry].mean())),
                   final_half_second_torso_range_deg=float(np.degrees(np.ptp(yaw[tail]))),
                   rear_step_cm=float(-100 * delta[tail, swing, :2].mean(axis=0) @ forward),
                   rear_ankle_lift_cm=float(100 * delta[:, swing, 2].max()),
                   rear_airborne_intervals_s=significant,
                   hold_both_feet_supported=bool(contacts[tail].all()),
                   visitor_contact_ticks=int(visits.sum()), min_pelvis_height_m=float(poses[:,2].min()),
                   final_arms=arms)
    write_json(folder / "invite_metrics.json", metrics, indent=2)
    return metrics


def render(folder, side, path, metrics):
    rec = load_recording(folder)
    sign = 1 if side == "left" else -1
    main = CameraView([.12, sign * .24, .78], -sign * 151., -13., 2.62)
    title = f"Exhibit on G1's {side}"
    turn_trace = None
    if abs(metrics["initial_exhibit_bearing_deg"]) > 150:
        with np.load(folder / "executed_trajectory.npz") as measured:
            turn_trace = np.degrees(np.unwrap(measured["torso_yaw"])) - metrics["entry_torso_yaw_deg"]
        main = CameraView([-.10, 0., .80], -sign * 77., -16., 3.05)
        title = f"Rear exhibit   |   {side.title()} turn"
    feet = CameraView([-.02, 0., .20], 0., -47., 1.02)
    with rec.scene.open_renderer(width=640, height=448) as renderer:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (1280, 528))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open {path}")
        try:
            for i in video_indices(rec):
                renderer.set_pose(rec.qpos[i], rec.visitor[i])
                frame = np.full((528, 1280, 3), (31, 27, 22), np.uint8)
                for col, view in enumerate((main, feet)):
                    left = col * 640
                    frame[42:490, left:left + 640] = cv2.cvtColor(renderer.render(view), cv2.COLOR_RGB2BGR)
                pivot = "left" if side == "right" else "right"
                clock = f"invite_to_exhibit     {rec.times[i]:.2f} s"
                if turn_trace is not None:
                    direction = "left" if turn_trace[i] >= 0 else "right"
                    clock += f"     Torso: {abs(turn_trace[i]):.1f} deg {direction}"
                labels = [(f"{title}   |   measured MuJoCo motion", (16, 28)),
                          ("Feet   |   elevated rear view", (656, 28)),
                          (clock, (16, 515)),
                          (f"{pivot.title()} pivot    /    {side.title()} foot steps back", (656, 515))]
                for label, xy in labels:
                    cv2.putText(frame, label, xy, cv2.FONT_HERSHEY_SIMPLEX, .62, (225, 233, 240), 1, cv2.LINE_AA)
                writer.write(frame)
        finally:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    settings = read_json(args.trial / "trial.json")["settings"]
    side = args.side or settings.get("turn_side") or settings["exhibit_side"]
    metrics = measure(args.trial, side, settings["scene"], override_side=args.side)
    side = metrics["rear_foot"]
    if settings.get("invite_evaluation"):
        from evaluation.scripts.score_invite_semicircle import failures

        metrics["failures"] = failures(dict(side=side, target_turn_deg=settings["invite_evaluation"]["target_turn_deg"]), metrics)
        write_json(args.trial / "invite_metrics.json", metrics, indent=2)
    print(metrics)
    if args.video:
        render(args.trial, side, args.video, metrics)
