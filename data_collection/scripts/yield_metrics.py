"""Measure radial retreat and swept-lane clearance on the actual physics trajectory."""

import numpy as np

from data_collection.scripts.approach_route import ramp_travel


def yield_metrics(sim, cfg):
    t = sim["time_s"]
    robot = sim["qpos"][:, :2]
    visitor = sim["visitor_xy_yaw"][:, :2]
    travel = visitor[-1] - visitor[0]
    length = np.linalg.norm(travel)
    if length < 0.01:
        return {"behavior_passed": False, "reason": "Visitor did not move"}
    course = travel / length
    left = np.array([course[1], -course[0]])
    along = (robot - visitor) @ course
    lateral = (robot - visitor[0]) @ left
    delta = visitor - robot
    distance = np.linalg.norm(delta, axis=1)
    facing_error = np.degrees(
        abs(np.angle(np.exp(1j * (np.arctan2(delta[:, 1], delta[:, 0]) - sim["torso_yaw"]))))
    )
    walk_start = cfg["walk_start_s"]
    moving = t >= walk_start
    final = t >= t[-1] - 2.0
    target = cfg["yield_response"]["target_m"]
    band = abs(distance - target) <= 0.10
    signed_travel = (robot - robot[0]) @ course
    # A blocked, shortened, deflected, or artificially paused visitor must fail.
    duration = cfg["walk_end_s"] - walk_start
    elapsed = t - walk_start
    expected = np.array([cfg["speed_m_s"] * ramp_travel(e, duration, 0.7) for e in elapsed])
    if cfg["pass_speed_m_s"]:
        extra = [ramp_travel(e - 2.0, duration - 2.0, 0.8) for e in elapsed]
        expected += (cfg["pass_speed_m_s"] - cfg["speed_m_s"]) * np.array(extra)
    # Check the authored course relative to the measured starting geometry.
    initial = visitor[0] - robot[0]
    theta = np.arctan2(initial[1], initial[0]) + np.pi + np.deg2rad(cfg["course_offset_deg"])
    planned = visitor[0] + expected[:, None] * [np.cos(theta), np.sin(theta)]
    route_error = float(np.linalg.norm(planned - visitor, axis=1).max())
    metrics = dict(
        route=cfg["route_id"],
        initial_distance_m=float(distance[0]),
        final_distance_m=float(distance[-1]),
        min_distance_m=float(distance.min()),
        visitor_travel_m=float(length),
        visitor_path_error_m=route_error,
        facing_p95_deg=float(np.percentile(facing_error[moving], 95)),
        max_facing_error_deg=float(facing_error[moving].max()),
        contact_samples=int(sim["contact"].sum()),
    )
    checks = dict(
        initial_gap=abs(distance[0] - cfg["initial_distance_m"]) < 0.03,
        visitor_on_schedule=route_error < 0.015,
        no_contact=metrics["contact_samples"] == 0,
        comfortable=distance.min() >= 0.75,
        facing=metrics["facing_p95_deg"] <= 15 and metrics["max_facing_error_deg"] <= 35,
    )
    if cfg["pass_speed_m_s"] == 0:
        retreat = float(signed_travel[final].mean() - signed_travel[np.searchsorted(t, walk_start)])
        drift = float(np.linalg.norm(robot[final] - robot[final][0], axis=1).max())
        fraction = float(band[moving].mean())
        cross = float(abs(lateral - lateral[0]).max())
        metrics.update(
            net_retreat_m=retreat,
            tracking_in_band_fraction=fraction,
            final_2s_drift_m=drift,
            max_lateral_shift_m=cross,
        )
        checks.update(
            reversed=retreat >= 0.12,
            tracked=fraction >= 0.75,
            settled=drift <= 0.05 and band[final].all(),
            radial_response=cross < 0.2,
        )
    else:
        crossed = np.flatnonzero(along <= 0)
        encounter = abs(along) <= 0.35
        continued = float(-along[-1])
        if crossed.size and encounter.any():
            i = int(crossed[0])
            margin = float(sim["corridor_margin_m"][encounter].min())
            clearance = float(abs(lateral[encounter]).min())
            after = np.arange(len(t)) >= i
            post = float(sim["corridor_margin_m"][after].min())
            shift = float(lateral[i] - lateral[0])
            metrics.update(
                pass_time_s=float(t[i]),
                signed_lateral_shift_at_pass_m=shift,
                pelvis_lane_offset_at_pass_m=float(lateral[i]),
                min_encounter_offset_m=clearance,
                min_encounter_lane_margin_m=margin,
                min_post_pass_lane_margin_m=post,
            )
            expected_sign = np.sign(cfg["course_offset_deg"])
            checks.update(
                sidestepped=shift * expected_sign >= 0.50 and clearance >= 0.70,
                lane_clear=margin >= 0.05 and post >= 0.05,
            )
        else:
            checks.update(sidestepped=False, lane_clear=False)
        metrics["visitor_progress_past_g1_m"] = continued
        checks["walked_past"] = continued >= 0.50
    metrics["checks"] = {k: bool(v) for k, v in checks.items()}
    metrics["behavior_passed"] = all(metrics["checks"].values())
    return metrics
