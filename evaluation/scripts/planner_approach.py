"""Evaluate a free, planner-only approach to a fixed visitor."""

from collections import defaultdict
import math

from common.scripts.json_files import write_json
from data_collection.scripts.near_visitor_teacher import HandoverFrame


START_M = 2.00
TARGET_M = 0.90
LOW_M = 0.85
HIGH_M = 0.95
HOLD_S = 2.0
SPEED_TOLERANCE_M_S = 0.05


def validate_settings(settings):
    """Reject incompatible trial inputs before opening a simulation session."""
    incompatible = (
        "checkpoint", "capture_only", "demonstration_reference", "standing_hand_policy",
        "handshake_demo", "pilot", "paired_probe", "paired_start", "invite_evaluation",
    )
    if (
        settings.get("mode", "scripted") != "scripted"
        or any(key in settings for key in incompatible)
        or settings.get("skills") != [{"time_s": 0, "skill": "approach_visitor"}]
        or "visitor" in settings
    ):
        raise ValueError("Planner approach requires one scripted approach_visitor and no visitor override or policy")
    cfg = settings["planner_approach"]
    keys = {"max_speed_m_s", "min_speed_m_s", "distance_gain_s_inv", "braking_horizon_s", "stop_buffer_m"}
    if set(cfg) != keys or any(not math.isfinite(value) or value <= 0 for value in cfg.values()):
        raise ValueError("Planner approach requires finite positive speed and braking settings")
    if cfg["min_speed_m_s"] > cfg["max_speed_m_s"] or cfg["stop_buffer_m"] >= START_M - TARGET_M:
        raise ValueError("Invalid planner speed bounds or stop buffer")
    if not math.isfinite(settings["duration_s"]) or settings["duration_s"] <= HOLD_S:
        raise ValueError("Planner approach duration must allow a two-second hold")


def pelvis_yaw(quaternion):
    w, x, y, z = quaternion
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Approach:
    """Use predicted remaining distance to slow down, then latch native idle."""

    def __init__(self, visitor, yaw, cfg):
        self.visitor = visitor
        self.frame = HandoverFrame(yaw)
        self.facing = [math.cos(yaw), math.sin(yaw), 0.0]
        self.cfg = cfg
        self.stop_s = None

    def command(self, time_s, xy, velocity):
        dx, dy = (target - actual for target, actual in zip(self.visitor, xy))
        distance = math.hypot(dx, dy)
        direction = [dx / distance, dy / distance, 0.0] if distance else [0.0] * 3
        closing = max(0.0, sum(v * d for v, d in zip(velocity, direction)))
        remaining = distance - TARGET_M - closing * self.cfg["braking_horizon_s"]
        if self.stop_s is None and remaining <= self.cfg["stop_buffer_m"]:
            self.stop_s = time_s
        if self.stop_s is not None:
            return self.frame.command(0, [0.0] * 3, self.facing, 0.0)
        speed = max(self.cfg["min_speed_m_s"], self.cfg["distance_gain_s_inv"] * remaining)
        return self.frame.command(1, direction, self.facing, min(speed, self.cfg["max_speed_m_s"]))


def assess(rows, stop_s, *, fell=False):
    """Score the terminal consecutive stopped interval from physics-rate observations."""
    dwell_start = None
    times = rows["time_s"]
    distances = rows["distance_m"]
    reached = False
    stop_distance = None
    for time_s, distance, speed, supported in zip(times, distances, rows["pelvis_speed_m_s"], rows["both_feet_supported"]):
        in_band = LOW_M <= distance <= HIGH_M
        reached |= in_band
        if stop_s is not None and time_s == stop_s:
            stop_distance = distance
        if stop_s is not None and time_s >= stop_s and in_band and supported and speed <= SPEED_TOLERANCE_M_S:
            if dwell_start is None:
                dwell_start = time_s
        else:
            dwell_start = None
    dwell_s = 0.0 if dwell_start is None else times[-1] - dwell_start
    minimum = min(distances)
    failures = []
    if any(rows["collision"]):
        failures.append("collision")
    if fell:
        failures.append("fall")
    if dwell_s < HOLD_S - 1e-9:
        if minimum < LOW_M:
            failures.append("overshot")
        elif not reached:
            failures.append("did_not_reach")
        else:
            failures.append("did_not_settle")
    return {
        "passed": not failures,
        "failures": failures,
        "initial_distance_m": distances[0],
        "minimum_distance_m": minimum,
        "final_distance_m": distances[-1],
        "stop_command_s": stop_s,
        "stop_distance_m": stop_distance,
        "settled_interval_s": None if dwell_start is None else [dwell_start, times[-1]],
        "settled_duration_s": dwell_s,
    }


def measure(physics, tracker, out, settings):
    """Run the navigation feedback loop and persist commands, poses and scores."""
    import numpy as np

    initial = physics.read_state()
    yaw = pelvis_yaw(initial.root_pose[3:7])
    xy = initial.root_pose[:2] + START_M * np.array([math.cos(yaw), math.sin(yaw)])
    physics.visitor.set_pose(x_m=xy[0], y_m=xy[1], yaw_rad=0.0)
    approach = Approach(xy, yaw, settings["planner_approach"])
    visitor_geom = physics.model.geom("evaluation_visitor_proxy").id
    foot_bodies = set(physics.feet)
    for body in range(1, physics.model.nbody):
        if physics.model.body_parentid[body] in foot_bodies:
            foot_bodies.add(body)
    rows = defaultdict(list)
    commands = []
    fell = False
    count = round(settings["duration_s"] / physics.dt)

    for index in range(count + 1):
        time_s = index * physics.dt
        state = physics.read_state()
        if not np.isfinite(state.qpos).all() or not np.isfinite(state.root_velocity).all():
            fell = True
            break
        distance = math.hypot(*(xy - state.root_pose[:2]))
        floor_bodies = set()
        visitor_contact = False
        for contact in physics.data.contact:
            visitor_contact |= visitor_geom in (contact.geom1, contact.geom2)
            if contact.geom1 == physics.floor:
                floor_bodies.add(physics.model.geom_bodyid[contact.geom2])
            elif contact.geom2 == physics.floor:
                floor_bodies.add(physics.model.geom_bodyid[contact.geom1])
        contact_seen = visitor_contact or bool(floor_bodies - foot_bodies)
        if index % physics.substeps == 0 and index < count and not fell:
            tracker.check_running()
            if index // physics.substeps < 8:
                tracker.request_planner()
            mode, movement, facing, speed = approach.command(time_s, state.root_pose[:2], state.root_velocity[:2])
            tracker.send_planner_command(mode, movement, facing, speed)
            commands.append([time_s, mode, *movement, *facing, speed])
        sample = {
            "time_s": time_s,
            "physics_time_s": state.physics_time_s,
            "qpos": state.qpos,
            "joint_pos_rad": state.joints,
            "root_velocity": state.root_velocity,
            "visitor_xy_yaw": [state.visitor.x_m, state.visitor.y_m, state.visitor.yaw_rad],
            "distance_m": distance,
            "pelvis_speed_m_s": math.hypot(*state.root_velocity[:2]),
            "both_feet_supported": physics.feet <= floor_bodies,
            "collision": contact_seen,
            "requested_skill": "planner_walk" if approach.stop_s is None else "planner_idle",
        }
        for key, value in sample.items():
            rows[key].append(value)
        if index == count or fell:
            break
        try:
            physics.step()
        except RuntimeError as error:
            if not str(error).startswith("Unstable simulated robot at "):
                raise
            fell = True

    np.savez_compressed(out / "executed_trajectory.npz", **rows, joint_names=physics.names)
    np.savetxt(out / "planner_commands.csv", commands, delimiter=",",
               header="time_s,mode,move_x,move_y,move_z,face_x,face_y,face_z,speed_m_s", comments="")
    np.savetxt(out / "distance.csv", np.column_stack((rows["time_s"], rows["distance_m"])),
               delimiter=",", header="time_s,distance_m", comments="")
    metrics = assess(rows, approach.stop_s, fell=fell)
    write_json(out / "planner_metrics.json", metrics, indent=2)
    plot_distance(out, rows, metrics)
    return {"samples": len(rows["time_s"]), "nominal_hz": 1 / physics.dt, **metrics}


def plot_distance(out, rows, metrics):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.axhspan(LOW_M, HIGH_M, color="tab:green", alpha=0.17, label="Acceptance band")
    axis.plot(rows["time_s"], rows["distance_m"], label="Measured pelvis distance")
    if metrics["stop_command_s"] is not None:
        axis.axvline(metrics["stop_command_s"], color="tab:red", linestyle="--", label="First idle command")
    if metrics["settled_interval_s"] is not None:
        axis.axvspan(*metrics["settled_interval_s"], color="tab:blue", alpha=0.12, label="Terminal settled interval")
    axis.set(xlabel="Simulation time (s)", ylabel="Horizontal distance (m)")
    axis.legend()
    figure.savefig(out / "distance.png", bbox_inches="tight")
