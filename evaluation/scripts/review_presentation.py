"""Score free G1 presentation handoffs from recorded physics, optionally render two views."""
import argparse
import itertools
from pathlib import Path

import cv2
import mujoco
import numpy as np

from common.scripts.json_files import read_json, write_json
from common.scripts.workspace import WORKSPACE_ROOT as ROOT
from evaluation.scripts.score_standing_hands import score
from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene


def horizontal_error(elbow, wrist, target):
    """Absolute angle between the forearm and the line to the site on the floor plane."""
    forearm = (wrist - elbow)[:2]
    direction = (target - elbow)[:2]
    if min(np.linalg.norm(forearm), np.linalg.norm(direction)) < 1e-6:
        raise ValueError("Undefined horizontal pointing angle")
    cross = forearm[0] * direction[1] - forearm[1] * direction[0]
    return float(np.degrees(np.arctan2(abs(cross), forearm @ direction)))


def physics_metrics(folder, config):
    model = mujoco.MjModel.from_xml_path(str(ROOT / config["scene"]))
    data = mujoco.MjData(model)
    side = config["station"]["side"]
    start, stop = [s["time_s"] for s in config["skills"][1:]]
    feet = {model.body(s + "_ankle_roll_link").id for s in ("left", "right")}
    boxes = [i for i, kind in enumerate(model.geom_type)
             if kind == mujoco.mjtGeom.mjGEOM_BOX and model.geom_bodyid[i] in feet]
    corners = np.array(list(itertools.product([-1, 1], repeat=3))) * model.geom_size[boxes, None, :]
    stand = {model.geom(name).id for name in ("stand_base", "stand_post", "stand_poster")}
    floor = model.geom("floor").id
    visitor = model.geom("evaluation_visitor_proxy").id
    with np.load(folder / "footfall_trace.npz", allow_pickle=False) as trace:
        t, poses, visitors = (trace[k] for k in ("time_s", "qpos", "visitor_xy_yaw"))
    if (len(t) != round(config["duration_s"] * 200) or not np.allclose(t, np.arange(len(t)) / 200)
            or not np.isfinite(poses).all() or len(poses) != len(t) or len(visitors) != len(t)):
        raise ValueError("Incomplete physics trace")
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as executed:
        last = executed["qpos"][-1]
    errors = []
    unsupported = visitor_hits = stand_hits = floor_hits = 0
    margin = np.inf
    for i, pose in enumerate(np.vstack((poses, last))):
        data.qpos[:] = pose
        x, y, yaw = visitors[min(i, len(t) - 1)]
        data.mocap_pos[0, :2] = [x, y]
        data.mocap_quat[0] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        mujoco.mj_forward(model, data)
        support = set()
        for contact in data.contact:
            pair = {contact.geom1, contact.geom2}
            visitor_hits += int(visitor in pair)
            stand_hits += int(bool(stand & pair))
            if floor in pair:
                body = model.geom_bodyid[next(iter(pair - {floor}))]
                if body in feet:
                    support.add(body)
                else:
                    floor_hits += 1
        unsupported += int(support != feet)
        # Conservative separating margin of each sole box on the two exclusion axes.
        zone = data.site("exclusion")
        soles = data.geom_xpos[boxes, None, :] + corners @ data.geom_xmat[boxes].reshape(-1, 3, 3).transpose(0, 2, 1)
        local = ((soles - zone.xpos) @ zone.xmat.reshape(3, 3))[:, :, :2]
        gaps = np.maximum(local.min(axis=1), -local.max(axis=1)) - model.site("exclusion").size[:2]
        margin = min(margin, gaps.max(axis=1).min())
        if stop - start >= 11.55 and 11.05 <= round(i / 200 - start, 4) < 11.55:
            errors.append(horizontal_error(data.body(side + "_elbow_link").xpos,
                                           data.body(side + "_wrist_yaw_link").xpos,
                                           data.site("poster_target").xpos))
    return dict(physics_checks=len(t) + 1, poster_local_y_m=float(data.site("poster_target").xpos[1]),
                unsupported_samples=unsupported, visitor_contacts=visitor_hits,
                stand_contacts=stand_hits, nonfoot_floor_contacts=floor_hits,
                sole_margin_cm=float(100 * margin),
                pointing_mae_deg=float(np.mean(errors)) if errors else None)


def review(folder):
    trial = read_json(folder / "trial.json")
    config = trial["settings"]
    if ([s["skill"] for s in config["skills"]] != ["wait_neutral", "present_exhibit", "wait_neutral"]
            or not config.get("standing_hand_policy") or not trial.get("checkpoint_sha256")):
        raise ValueError("Expected a checkpoint-driven presentation between neutral holds")
    standing = score(folder)
    entry, exit_hold = standing["segments"][1:]
    result = physics_metrics(folder, config)
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as executed:
        wrists = np.stack([executed[s + "_wrist_xyz_torso_m"] for s in ("left", "right")], axis=1)
        start, stop = [round(s["time_s"] * 50) for s in config["skills"][1:]]
        neutral = wrists[start - 25:start].mean(axis=0)
        change = np.linalg.norm(np.diff(wrists, axis=0), axis=2)
        result.update(
            final_wrist_error_cm=float(100 * np.linalg.norm(wrists[-25:].mean(axis=0) - neutral, axis=1).max()),
            peak_wrist_step_cm=float(100 * change.max()),
            return_peak_wrist_step_cm=float(100 * change[stop - 1:].max()),
            peak_wrist_lift_cm=float(100 * (wrists[start:stop, :, 2] - neutral[:, 2]).max()),
        )
    result.update(
        entry_step_rad=entry["max_measured_step_around_switch_rad"],
        exit_step_rad=exit_hold["max_measured_step_around_switch_rad"],
        settled_s=exit_hold["both_wrists_settled_within_3cm_s"],
        checkpoint_sha256=trial["checkpoint_sha256"],
    )
    write_json(folder / "presentation_metrics.json", result, indent=2)
    return result


def render(folder, output, poster_y):
    config = read_json(folder / "trial.json")["settings"]
    scene = ReplayScene(config["scene"])
    sign = 1 if config["station"]["side"] == "left" else -1
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as data:
        poses, visitors = data["qpos"], data["visitor_xy_yaw"]
    visitor = visitors[0, :2]
    distance = 4.24 + .56 * max(0., np.linalg.norm(visitor) - 2.24)
    close = CameraView([.05, .058 * sign, .989], 180 + sign, -6, 1.64)
    if output.exists():
        raise FileExistsError(output)
    with scene.open_renderer(width=1024, height=640) as renderer:
        renderer.set_pose(poses[0], visitors[0])
        wide = CameraView([.85, .5 * (visitor[1] + poster_y), .86], 180 - 12 * sign, -16, distance)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 50, (1632, 640))
        if not writer.isOpened():
            raise RuntimeError("Cannot open review video")
        try:
            for pose, visitor_pose in zip(poses, visitors, strict=True):
                renderer.set_pose(pose, visitor_pose)
                frame = np.column_stack([renderer.render(wide), renderer.render(close)[:, 208:816]])
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    metrics = review(args.trial)
    print(metrics)
    if args.video:
        render(args.trial, args.video, metrics["poster_local_y_m"])
