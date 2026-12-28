"""Compare ARDY visitor trials on the same visitor trace and audit the online update log."""
import argparse
from pathlib import Path

import numpy as np

from common.scripts.json_files import read_json, write_json


def timing(times, targets, updates):
    dt = float(times[1] - times[0])
    cursor = 0
    costs = []
    misses = 0
    for step in updates:
        size = step["frames"]
        if step["frame"] != cursor or not 0 < size <= len(times) - cursor:
            raise ValueError("Noncontiguous update log")
        if not np.isclose(step["heading_deg"], targets[cursor]):
            raise ValueError("Command differs from current bearing")
        costs.append(step["compute_s"])
        misses += int(costs[-1] > size * dt)
        cursor += size
    if cursor != len(times):
        raise ValueError("Incomplete update log")
    return dict(updates=len(costs), missed_budgets=misses, mean_ms=float(np.mean(costs) * 1000),
                p95_ms=float(np.percentile(costs, 95) * 1000), max_ms=max(costs) * 1000)


def audit_forecasts(visitor, updates, scale=1.0):
    """Reconstruct the entire P horizon using only samples at update boundaries."""
    last = None
    for step in updates:
        i = step["frame"]
        angles = np.asarray(step["forecast_deg"])
        if angles.ndim != 1 or len(angles) < step["frames"]:
            raise ValueError("Forecast must cover committed frames")
        velocity = np.zeros(2) if last is None else (visitor[i] - visitor[last]) / (i - last)
        positions = visitor[i] + np.arange(len(angles))[:, None] * velocity * scale
        expected = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))
        np.testing.assert_allclose(angles, expected, atol=1e-8)
        last = i


def compare(motion, replay, include_prediction=False, partial=False):
    updates = read_json(motion / "O/updates.json", reject_nonfinite=True)
    result = {}
    with np.load(replay / ("O" if partial else "L") / "kinematics.npz") as baseline:
        times = baseline["time_s"]
        visitor = baseline["visitor_xy_m"]
        targets = baseline["target_deg"]
    result["timing"] = timing(times, targets, updates)
    names = ["O"] if partial else ["L", "O"]
    cases = {"Q25": .25, "Q50": .50, "Q75": .75} if partial else {}
    if include_prediction or partial:
        cases["P"] = 1.0
    for name, scale in cases.items():
        predictions = read_json(motion / name / "updates.json", reject_nonfinite=True)
        key = "prediction_timing" if name == "P" else f"{name}_timing"
        result[key] = timing(times, targets, predictions)
        if [u["frame"] for u in predictions] != [u["frame"] for u in updates]:
            raise ValueError(f"O and {name} must replan on the same frames")
        audit_forecasts(visitor, predictions, scale)
        names.append(name)
    for name in names:
        metrics = read_json(replay / name / "metrics.json")
        with np.load(replay / name / "kinematics.npz") as frames:
            np.testing.assert_array_equal(times, frames["time_s"])
            np.testing.assert_array_equal(visitor, frames["visitor_xy_m"])
            roll = np.abs(frames["torso_roll_deg"])
            pitch = np.abs(frames["torso_pitch_deg"])
        with np.load(motion / name / "motion.npz") as poses:
            np.testing.assert_array_equal(times, poses["time_s"])
            velocity = np.diff(poses["joint_pos_rad"], axis=0) / np.diff(times)[:, None]
            jerk = np.diff(velocity, n=2, axis=0) / (times[1] - times[0]) ** 2
        result[name] = dict(
            **metrics["visitor"], cycles=metrics["wave"]["complete_cycles"],
            raised_fraction=metrics["wave"]["raised_fraction"],
            mean_abs_roll_deg=float(roll.mean()), mean_abs_pitch_deg=float(pitch.mean()),
            peak_abs_roll_deg=float(roll.max()), peak_speed_rad_s=float(np.abs(velocity).max()),
            rms_jerk_rad_s3=float(np.sqrt(np.mean(jerk ** 2))),
        )
        if partial:
            result[name]["pelvis_mae_deg"] = metrics["pelvis_deg"]["mae"]
            result[name]["final_torso_deg"] = metrics["torso_deg"]["final"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--include-prediction", action="store_true")
    mode.add_argument("--partial", action="store_true", help="Compare O, Q25, Q50, Q75 and P")
    args = parser.parse_args()
    scores = compare(args.motion, args.replay, args.include_prediction, args.partial)
    write_json(args.replay / "comparison.json", scores, indent=2)
