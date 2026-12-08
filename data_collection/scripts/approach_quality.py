"""Behavior checks on measured physics states for stationary and incoming visitors."""

import numpy as np


def turn_first_metrics(physics, cfg):
    t = physics["time_s"]
    xy = physics["qpos"][:, :2]
    visitor = physics["visitor_xy_yaw"][:, :2]
    delta = visitor - xy
    distance = np.linalg.norm(delta, axis=1)
    bearing = np.arctan2(delta[:, 1], delta[:, 0])
    yaw = physics["torso_yaw"]
    angle = np.degrees(np.abs(np.angle(np.exp(1j * (bearing - yaw)))))
    commands = physics["commands"]
    released = np.flatnonzero(~physics["aligning"])
    release_s = float(commands[released[0], 0]) if released.size else float(t[-1])
    idx = np.abs(t - release_s).argmin()
    during_turn = t <= t[idx]
    after = t >= t[idx]
    ending = t >= t[-1] - 2
    close = abs(distance - cfg["desired_distance_m"]) <= 0.10
    first_close = np.flatnonzero(close & after)
    facing = np.column_stack((np.cos(yaw), np.sin(yaw)))
    # Signed travel in the robot's own forward direction, using measured pelvis motion.
    progress = np.r_[0.0, np.cumsum(np.sum(np.diff(xy, axis=0) * facing[:-1], axis=1))]
    horizon = int(round(0.5 / np.median(np.diff(t))))
    speed = (progress[horizon:] - progress[:-horizon]) / (t[horizon:] - t[:-horizon])
    speed_t = t[horizon:]
    window = (speed_t >= release_s + 0.5) & (speed_t <= cfg["walk_end_s"])
    advancing = float(speed[window].max()) if window.any() else 0.0
    turn_displacement = float(np.linalg.norm(xy[during_turn] - xy[0], axis=1).max())
    metrics = dict(
        route=cfg["route_id"],
        initial_distance_m=float(distance[0]),
        initial_facing_error_deg=float(angle[0]),
        turn_release_s=release_s,
        facing_error_at_release_deg=float(angle[idx]),
        turn_max_displacement_m=turn_displacement,
        post_turn_facing_p95_deg=float(np.percentile(angle[after], 95)),
        post_turn_max_facing_error_deg=float(angle[after].max()),
        first_in_band_s=float(t[first_close[0]]) if first_close.size else None,
        final_distance_m=float(distance[-1]),
        minimum_distance_m=float(distance.min()),
        final_2s_distance_range_m=[float(distance[ending].min()), float(distance[ending].max())],
        max_forward_speed_m_s=advancing,
        contact_samples=int(physics["contact"].sum()),
    )
    checks = dict(
        initial_geometry=abs(distance[0] - cfg["initial_distance_m"]) < 0.01 and angle[0] > 30,
        turn_first=bool(released.size)
        and angle[idx] <= cfg["turn_release_deg"] + 1
        and turn_displacement <= 0.16,
        approached=advancing >= 0.10 and bool(first_close.size),
        final_distance=bool(close[ending].all()),
        facing=metrics["post_turn_facing_p95_deg"] <= 15,
        no_contact=not metrics["contact_samples"],
    )
    if cfg["speed_m_s"] > 0:
        moving = (t >= cfg["walk_start_s"] + 0.04) & (t < cfg["walk_end_s"])
        tracking = moving & (t >= t[first_close[0]] if first_close.size else False)
        in_band = float(close[tracking].mean()) if tracking.any() else 0.0
        backward = np.maximum.accumulate(progress[moving]) - progress[moving]
        peak_retreat = float(backward.max())
        at_target = (distance[horizon:] <= cfg["desired_distance_m"] + 0.12) & window
        slowest = float(speed[at_target].min()) if at_target.any() else 0.0
        measured_visitor_speed = np.linalg.norm(visitor[moving][-1] - visitor[moving][0]) / np.ptp(
            t[moving]
        )
        metrics.update(
            peak_retreat_m=peak_retreat,
            near_target_min_forward_speed_m_s=slowest,
            tracking_in_band_fraction=in_band,
            moving_visitor_speed_m_s=float(measured_visitor_speed),
        )
        checks.update(
            visitor_speed=abs(measured_visitor_speed - cfg["speed_m_s"]) < 0.01,
            braked_and_retreated=advancing - slowest >= 0.10
            and slowest < -0.04
            and peak_retreat >= 0.12,
            tracking=in_band >= 0.75 and distance.min() >= cfg["desired_distance_m"] - 0.15,
        )
    else:
        checks["visitor_stationary"] = np.linalg.norm(visitor - visitor[0], axis=1).max() < 1e-5
        checks["settled"] = np.linalg.norm(xy[ending] - xy[ending][0], axis=1).max() < 0.04
    metrics["checks"] = {key: bool(value) for key, value in checks.items()}
    return dict(metrics, behavior_passed=all(checks.values()))
