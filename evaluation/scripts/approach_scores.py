"""Score the measured pelvis distance and torso facing during one approach command."""

from pathlib import Path

import numpy as np


HOLD_S = 2.0
DISTANCE_BAND_M = (0.80, 1.00)
MAX_FACING_DEG = 15.0


def score_tracking(rows, start_s, *, safe, target_m):
    """Score every physics sample after acquisition, including stops and reversals."""
    times = np.asarray(rows["time_s"])
    distance = np.asarray(rows["distance_m"])
    angle = np.abs(rows["facing_error_deg"])
    mask = times >= start_s
    in_range = (distance >= DISTANCE_BAND_M[0]) & (distance <= DISTANCE_BAND_M[1])
    aligned = angle <= MAX_FACING_DEG
    hits = np.flatnonzero(in_range & aligned)
    failures = [] if safe else ["safety"]
    result = {
        "tracking_start_s": start_s,
        "initial_distance_m": float(distance[0]),
        "minimum_distance_m": float(distance.min()),
        "final_distance_m": float(distance[-1]),
        "first_on_target_s": float(times[hits[0]]) if hits.size else None,
        "tracking_samples": int(mask.sum()),
        "failures": failures,
    }
    if mask.any():
        result.update(
            min_m=float(distance[mask].min()),
            max_m=float(distance[mask].max()),
            max_error_deg=float(angle[mask].max()),
            mean_abs_distance_error_m=float(np.mean(np.abs(distance[mask] - target_m))),
            mean_abs_facing_error_deg=float(angle[mask].mean()),
            distance_fraction=float(in_range[mask].mean()),
            facing_fraction=float(aligned[mask].mean()),
            joint_fraction=float((in_range[mask] & aligned[mask]).mean()),
        )
        if not in_range[mask].all():
            failures.append("distance")
        if not aligned[mask].all():
            failures.append("facing")
    else:
        failures.append("no_tracking_samples")
    result["passed"] = not failures
    return result


def score_arc(rows, start_s, arc_s, *, safe, target_m):
    """Keep the walk-in, moving arc and subsequent hold distinct."""
    if start_s is None:
        failures = ["trigger_not_reached"]
        if not safe:
            failures.append("safety")
        return dict(passed=False, tracking_start_s=None, tracking_samples=0, failures=failures)

    result = score_tracking(rows, start_s, safe=safe, target_m=target_m)
    times = np.asarray(rows["time_s"])
    # Match the simulation timestamps, rounded to nanoseconds in measure().
    end_s = round(start_s + arc_s, 9)
    result["arc_end_s"] = end_s
    if times[-1] < end_s:
        result["failures"].append("incomplete_arc")
        result["passed"] = False
        return result

    for name, start, mask in (("arc", start_s, (times >= start_s) & (times < end_s)),
                              ("hold", end_s, times >= end_s)):
        window = {key: np.asarray(rows[key])[mask]
                  for key in ("time_s", "distance_m", "facing_error_deg")}
        result[name] = score_tracking(window, start, safe=safe, target_m=target_m)
    return result


def measure_hold(trace, start, end, sample_hz):
    """Use a half-open command interval. The next intention owns the boundary sample."""
    times = trace["time_s"]
    epsilon = 1e-8
    hold = (times >= max(start, end - HOLD_S) - epsilon) & (times < end - epsilon)
    result = {"terminal_window_s": [max(start, end - HOLD_S), end],
              "samples": int(hold.sum()), "distance_and_facing_passed": None}
    measured = times[hold]
    if not len(measured):
        return {**result, "status": "incomplete_hold"}
    pelvis = trace["qpos"][hold, :2]
    delta = trace["visitor_xy_yaw"][hold, :2] - pelvis
    distance = np.linalg.norm(delta, axis=1)
    if not np.all(np.isfinite(distance)):
        return {**result, "status": "invalid_geometry"}
    result.update(final_distance_m=float(distance[-1]),
                  terminal_distance_range_m=[float(distance.min()), float(distance.max())])
    dt = 1 / sample_hz
    if (end - start < HOLD_S - epsilon or len(measured) < round(HOLD_S * sample_hz)
            or measured[0] > end - HOLD_S + dt + epsilon or end - measured[-1] > dt + epsilon
            or np.any(np.diff(measured) <= 0) or np.any(np.diff(measured) > 1.5 * dt)):
        return {**result, "status": "incomplete_hold"}
    if "accepted_skill" in trace and not np.all(trace["accepted_skill"][hold] == "approach_visitor"):
        return {**result, "status": "skill_not_active"}
    if "torso_yaw" not in trace:
        return {**result, "status": "missing_torso_yaw"}
    yaw = trace["torso_yaw"][hold]
    if not np.all(np.isfinite(yaw)) or np.any(distance <= epsilon):
        return {**result, "status": "undefined_facing"}
    bearing = np.arctan2(delta[:, 1], delta[:, 0])
    offset = bearing - yaw
    error = np.abs(np.degrees(np.arctan2(np.sin(offset), np.cos(offset))))
    distance_ok = np.all((distance >= DISTANCE_BAND_M[0] - epsilon)
                         & (distance <= DISTANCE_BAND_M[1] + epsilon))
    facing_ok = error.max() <= MAX_FACING_DEG + epsilon
    return {**result, "status": "scored", "final_facing_error_deg": float(error[-1]),
            "terminal_max_facing_error_deg": float(error.max()),
            "distance_in_band": bool(distance_ok), "facing_in_band": bool(facing_ok),
            "distance_and_facing_passed": bool(distance_ok and facing_ok)}


def segment_footfalls(trace, start, end, scene):
    from evaluation.scripts.forward_landings import forward_landings

    times = trace["time_s"]
    inside = (times >= start - 1e-8) & (times < end - 1e-8)
    indices = np.flatnonzero(inside & (trace["accepted_skill"] == "approach_visitor"))
    if not len(indices):
        return {"status": "skill_not_active"}
    segment = {k: trace[k][indices] for k in ("time_s", "qpos", "visitor_xy_yaw", "contact")}
    if not np.allclose(np.diff(segment["time_s"]), 0.005, rtol=0, atol=1e-7):
        raise ValueError("Expected contiguous 200 Hz approach measurements")
    segment["time_s"] = segment["time_s"] - start
    result = forward_landings(segment, scene)
    first = next((e for e in result["events"] if e["forward_m"] >= 0.03), None)
    return {**result, "first_forward_landing": first, "contact_samples": int(segment["contact"].sum()),
            "status": "scored"}


def approach_scores(folder: Path, trajectory, start, end, sample_hz, scene=None):
    # Older pilot trials saved torso heading only in the 200 Hz physics recording.
    result = measure_hold(trajectory, start, end, sample_hz)
    physics = folder / "pilot_trajectory.npz"
    if result["status"] == "missing_torso_yaw" and physics.is_file():
        with np.load(physics, allow_pickle=False) as trace:
            result = measure_hold(trace, start, end, 200)
    footfalls = folder / "footfall_trace.npz"
    if scene is not None and footfalls.is_file():
        with np.load(footfalls, allow_pickle=False) as trace:
            result["footfalls"] = segment_footfalls(trace, start, end, scene)
    return result
