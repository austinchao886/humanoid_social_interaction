"""Compare a saved 25 Hz ARDY visitor clip against complete SONIC physics traces."""
import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common.scripts.json_files import read_json, write_json
from common.scripts.workspace import WORKSPACE_ROOT
from evaluation.scripts.kinematic_replay import render_poses, validate
from evaluation.scripts.visitor_tracking_metrics import angular_error, raised_ranges
from execution_backend.sim.scripts.scene_renderer import ReplayScene
from motion_models.scripts.ardy_reference import resample


SCENE = "execution_backend/sim/scenes/g1_visitor.xml"


def _rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def joint_errors(names, expected, actual):
    if actual.ndim != 2 or actual.shape != expected.shape or actual.shape[1] != len(names) or len(actual) < 51:
        raise ValueError("Need matching joint trajectories longer than one second")
    lower = np.array([any(part in name for part in ("hip", "knee", "ankle")) for name in names])
    if lower.sum() != 12 or len(names) != 29:
        raise ValueError("Expected named G1 joints")
    delta = np.degrees(actual - expected)
    # Estimate alignment separately. Never shift the reported tracking errors.
    costs = [_rmse(expected[25:-25] - actual[25+k:len(actual)-25+k]) for k in range(-25, 26)]
    return dict(joint_rmse_deg=_rmse(delta), leg_rmse_deg=_rmse(delta[:, lower]),
                upper_rmse_deg=_rmse(delta[:, ~lower]), alignment_ms=20 * (int(np.argmin(costs)) - 25))


def _support(model, poses, period):
    data = mujoco.MjData(model)
    floor = model.geom("floor").id
    feet = {model.body(side + "_ankle_roll_link").id for side in ("left", "right")}
    counts = []
    slip = []
    last = {}
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        current = {}
        for c in data.contact:
            if floor not in (c.geom1, c.geom2):
                continue
            geom = c.geom2 if c.geom1 == floor else c.geom1
            body = model.geom_bodyid[geom]
            if body not in feet:
                continue
            rotation = data.xmat[body].reshape(3, 3)
            if geom in last:
                local, world = last[geom]
                shift = data.xpos[body] + rotation @ local - world
                slip.append(np.linalg.norm(shift[:2]) / period)
            current[geom] = (rotation.T @ (c.pos - data.xpos[body]), c.pos.copy())
        counts.append(len({model.geom_bodyid[g] for g in current}))
        last = current
    return dict(double_support=float(np.mean(np.array(counts) == 2)),
                no_support=float(np.mean(np.array(counts) == 0)),
                contact_speed_p95_cm_s=float(100 * np.percentile(slip, 95)) if slip else None)


def _social(times, frames, metrics):
    ranges = raised_ranges(times, frames["right_wrist_torso_m"][:, 1], frames["wrist_above_shoulder_m"])
    return dict(torso_mae_deg=metrics["visitor"]["mae_deg"],
                max_raised_range_cm=float(100 * ranges.max()),
                activity=metrics["visitor"]["right_activity"],
                cycles=metrics["wave"]["complete_cycles"],
                raised=metrics["wave"]["raised_fraction"],
                mean_roll_deg=float(np.abs(frames["torso_roll_deg"]).mean()),
                final_torso_deg=float(frames["torso_deg"][-1]))


def _trial(folder, model, reference, digest, visitor):
    meta = read_json(folder / "trial.json")
    n = len(reference["time_s"])
    if (meta["demonstration_sha256"] != digest or meta["samples"] != n
            or meta["nominal_hz"] != 50 or meta["settings"]["scene"] != SCENE):
        raise ValueError("Incompatible trial or reference")
    with np.load(folder / "footfall_trace.npz") as trace:
        poses = trace["qpos"]
        times = trace["time_s"]
        period = float(times[1] - times[0])
        if period <= 0 or not np.isclose(round(.02 / period) * period, .02):
            raise ValueError("Expected a trace sampled at a multiple of 50 Hz")
        step = round(.02 / period)
        np.testing.assert_allclose(times, np.arange(n * step) * period, atol=1e-7)
        np.testing.assert_allclose(trace["visitor_xy_yaw"][::2 * step, :2], visitor, atol=1e-6)
        contacts = int(trace["contact"].sum())
    names = reference["joint_names"]
    indices = [model.joint(str(name)).qposadr[0] for name in names]
    actual = poses[::step]
    scores = joint_errors(names, reference["reference_joint_pos_rad"], actual[:, indices])
    target = Rotation.from_quat(np.roll(reference["reference_root_quat_wxyz"], -1, axis=1))
    measured = Rotation.from_quat(np.roll(actual[:, 3:7], -1, axis=1))
    displacement = poses[:, :2] - poses[0, :2]
    scores.update(_support(model, poses, period))
    scores.update(control_frames=n, physics_frames=len(poses))
    scores.update(pelvis_orientation_mae_deg=float(np.degrees((target.inv() * measured).magnitude()).mean()),
                  startup_offset_cm=float(100 * np.linalg.norm(poses[0, :2])),
                  max_drift_cm=float(100 * np.linalg.norm(displacement, axis=1).max()),
                  final_drift_cm=float(100 * np.linalg.norm(displacement[-1])),
                  min_height_m=float(poses[:, 2].min()), visitor_contact_ticks=contacts)
    return actual[::2], scores


def _plots(times, series, out):
    for filename, title, axes in (
        ("heading", "G1 orientation", (("Torso yaw (deg)", "torso_deg"),
                                      ("Pelvis yaw (deg)", "pelvis_deg"))),
        ("wrist", "Right wrist", (("Lateral in torso frame (cm)", "lateral"),
                                   ("Height above shoulder (cm)", "height"))),
    ):
        fig, panels = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
        fig.suptitle(title + "   /   Q25 and SONIC", fontsize=16, weight="bold")
        for panel, (label, key) in zip(panels, axes):
            if filename == "heading":
                panel.plot(times, series["Q25"]["target_deg"], ":", color="#475366", label="Visitor from origin")
            for (name, f), color in zip(series.items(), ["#142a48", "#d95521", "#00887e", "#794cbd"]):
                if key == "lateral":
                    y = f["right_wrist_torso_m"][:, 1] * 100
                elif key == "height":
                    y = f["wrist_above_shoulder_m"] * 100
                else:
                    y = f[key]
                panel.plot(times, y, label=name, color=color, lw=2 if name == "Q25" else 1.5)
            panel.set_ylabel(label)
            panel.grid(alpha=.22)
            panel.set_xlim(0, 10)
        panels[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.19), frameon=False)
        panels[1].set_xlabel("Simulation time (s)")
        fig.savefig(out / (filename + ".png"), dpi=145)
        plt.close(fig)


def compare(source, reference_path, trials, out):
    if len(trials) != 3 or len({p.resolve() for p in trials}) != 3:
        raise ValueError("Provide three distinct simulation trials")
    scene = ReplayScene(SCENE)
    model = mujoco.MjModel.from_xml_path(str(WORKSPACE_ROOT / SCENE))
    schedule = read_json(source / "constraints.json", reject_nonfinite=True)
    visitor = np.asarray(schedule["visitor_xy_m"])
    target = np.asarray(schedule["heading_deg"])
    digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    with np.load(source / "motion.npz") as clip, np.load(reference_path) as ref:
        validate(clip)
        times = clip["time_s"]
        np.testing.assert_allclose(schedule["time_s"], times)
        expected = resample(clip, "wave_greet")
        for key, values in expected.items():
            if key in ("joint_names", "skill_id"):
                np.testing.assert_array_equal(ref[key], values)
            else:
                np.testing.assert_allclose(ref[key], values, atol=1e-7)
        poses = scene.joint_trajectory_to_qpos(clip["root_pose_wxyz_m"], clip["joint_names"],
                                               clip["joint_pos_rad"])
        runs = [_trial(folder, model, ref, digest, visitor) for folder in trials]
    out.mkdir(parents=True, exist_ok=False)
    base, metrics = render_poses(scene, poses, times, target, visitor, out / "Q25")
    series = {"Q25": base}
    results = {"Q25": _social(times, base, metrics)}
    for i, (actual, scores) in enumerate(runs, 1):
        name = f"R{i}"
        frames, metrics = render_poses(scene, actual, times, target, visitor, out / name)
        series[name] = frames
        scores.update(_social(times, frames, metrics))
        delta = frames["right_wrist_torso_m"] - base["right_wrist_torso_m"]
        scores["wrist_rmse_cm"] = 100 * _rmse(np.linalg.norm(delta, axis=1))
        scores["torso_reference_mae_deg"] = float(angular_error(frames["torso_deg"], base["torso_deg"]).mean())
        results[name] = scores
    _plots(times, series, out)
    write_json(out / "scores.json", results, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("trials", nargs=3, type=Path)
    args = parser.parse_args()
    compare(args.source, args.reference, args.trials, args.output)
