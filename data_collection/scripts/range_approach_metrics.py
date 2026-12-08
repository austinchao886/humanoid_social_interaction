"""Check complete native demonstrations with a distance-scaled approach phase."""

import numpy as np


def range_metrics(sim, config):
    time = sim["time_s"]
    xy = sim["qpos"][:, :2]
    visitor = sim["visitor_xy_yaw"][:, :2]
    delta = visitor - xy
    gap = np.linalg.norm(delta, axis=1)
    relative = np.arctan2(delta[:, 1], delta[:, 0]) - sim["torso_yaw"]
    error = np.abs(np.rad2deg(np.arctan2(np.sin(relative), np.cos(relative))))
    final = time >= time[-1] - 2.000001
    previous = np.column_stack(
        [np.interp(time[final] - 0.4, time, xy[:, i]) for i in range(2)]
    )
    speed = np.percentile(np.linalg.norm(xy[final] - previous, axis=1) / 0.4, 95)
    drift = np.linalg.norm(xy[final] - xy[final][0], axis=1).max()
    initial = config["initial_distance_m"]
    moving = config["pilot_motion"] == "incoming"
    visitor_travel = np.linalg.norm(visitor[-1] - visitor[0])
    expected_travel = (
        config["speed_m_s"]
        * (config["walk_end_s"] - config["walk_start_s"] - config["motion_ramp_s"])
        if moving
        else 0.0
    )
    direction = delta[0] / gap[0]
    during = (time >= config["walk_start_s"]) & (time < config["walk_end_s"])
    advance = (xy[during][-1] - xy[during][0]) @ direction
    checks = dict(
        complete=len(time) == round(config["duration_s"] * 200),
        initial=abs(gap[0] - initial) < 0.01,
        path=abs(visitor_travel - expected_travel) < 0.002,
        active=not moving or advance >= 0.12,
        distance=((gap[final] >= 0.8) & (gap[final] <= 1.0)).all(),
        facing=error[final].max() <= 15,
        settled=drift <= 0.05 and speed <= 0.06,
        upright=sim["qpos"][:, 2].min() > 0.45,
        clear=not np.any(sim["contact"]),
    )
    return dict(
        behavior_passed=bool(all(checks.values())),
        checks={k: bool(v) for k, v in checks.items()},
        initial_m=float(gap[0]),
        min_m=float(gap.min()),
        final_m=float(gap[-1]),
        final_2s_max_error_deg=float(error[final].max()),
        final_drift_m=float(drift),
        final_speed_p95_m_s=float(speed),
        visitor_travel_m=float(visitor_travel),
        robot_during_visitor_m=float(advance),
        contact_samples=int(np.sum(sim["contact"])),
    )
