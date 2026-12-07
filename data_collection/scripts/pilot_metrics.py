"""Score the same measured trajectories for planner demonstrations and learned rollouts."""

import numpy as np


def pilot_metrics(sim, cfg):
    t = sim["time_s"]
    xy = sim["qpos"][:, :2]
    visitor = sim["visitor_xy_yaw"][:, :2]
    offset = visitor - xy
    distance = np.linalg.norm(offset, axis=1)
    yaw = sim["torso_yaw"]
    error = np.rad2deg(abs(np.angle(np.exp(1j * (np.arctan2(offset[:, 1], offset[:, 0]) - yaw)))))
    near = cfg["initial_distance_m"] <= 1.0
    target = cfg["desired_distance_m"]
    band = abs(distance - target) <= 0.10
    aligned = np.flatnonzero(error <= 12)
    start = cfg["walk_start_s"]
    end = cfg["walk_end_s"]
    final = t >= t[-1] - 2
    # Allow time to reach the visitor on a far start; a near start is already tracking.
    tracking = t >= (start if near else start + 1.0)
    in_band = float(band[tracking].mean())
    turn_drift = (
        float(np.linalg.norm(xy[: aligned[0] + 1] - xy[0], axis=1).max()) if aligned.size else None
    )
    facing = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    progress = np.r_[0.0, np.cumsum((np.diff(xy, axis=0) * facing[:-1]).sum(axis=1))]
    motion = cfg["pilot_motion"]
    responses = {}
    if motion == "hold":
        hold = (t >= start) if near else final
        drift = float(np.linalg.norm(xy[hold] - xy[hold][0], axis=1).max())
        responses["hold_drift_m"] = drift
        responsive = drift <= (0.12 if near else 0.05)
    else:
        mid = (start + end) / 2
        segments = (
            [(start, mid, 1), (mid, end, -1)]
            if motion == "reverse"
            else [(start, end, 1 if motion == "away" else -1)]
        )
        responsive = True
        for a, b, sign in segments:
            sel = (t >= a) & (t <= b + 0.25)
            # Signed net travel, not just a transient backward/forward footfall.
            travel = float(sign * (progress[sel][-1] - progress[sel][0]))
            responses["forward_response_m" if sign > 0 else "retreat_response_m"] = travel
            responsive &= travel >= min(0.12, 0.35 * (b - a) * cfg["speed_m_s"])
    contact = int(np.count_nonzero(sim["contact"]))
    checks = dict(
        start=abs(distance[0] - cfg["initial_distance_m"]) <= 0.03,
        turned=turn_drift is not None and turn_drift <= 0.16 and t[aligned[0]] <= 4.0,
        facing=float(np.percentile(error[tracking], 95)) <= 15.0,
        final=bool(band[final].all()),
        comfortable=float(distance.min()) >= target - 0.15,
        tracking=in_band >= 0.75,
        response=responsive,
        no_contact=contact == 0,
    )
    return dict(
        route=cfg["route_id"],
        initial_distance_m=float(distance[0]),
        final_distance_m=float(distance[-1]),
        min_distance_m=float(distance.min()),
        tracking_in_band_fraction=in_band,
        facing_p95_deg=float(np.percentile(error[tracking], 95)),
        turn_drift_m=turn_drift,
        contact_samples=contact,
        **responses,
        checks={k: bool(v) for k, v in checks.items()},
        behavior_passed=bool(all(checks.values()))
    )
