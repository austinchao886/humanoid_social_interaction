"""Evaluate a native planner approach to a fixed or moving visitor."""

from collections import defaultdict
import math
from pathlib import Path

from common.scripts.json_files import write_json
from evaluation.scripts.poster_visit import POSTER_SCENES, VisitTrace
from evaluation.scripts.visitor_arc import VisitorArc, validate_arc
from evaluation.scripts.visitor_following import TARGET_M, VisitorFollower
from data_collection.scripts.near_visitor_teacher import HandoverFrame


START_M = 2.00
LOW_M = 0.85
HIGH_M = 0.95
HOLD_S = 2.0
SPEED_TOLERANCE_M_S = 0.05


def validate_settings(settings, *, handoff=False):
    """Reject incompatible trial inputs before opening a simulation session."""
    if "planner_handoff" in settings and type(settings["planner_handoff"]) is not bool:
        raise ValueError("planner_handoff must be a boolean")
    incompatible = (
        "capture_only", "demonstration_reference", "standing_hand_policy",
        "handshake_demo", "pilot", "paired_probe", "paired_start", "invite_evaluation",
    )
    if not handoff:
        incompatible += ("checkpoint",)
    if (
        settings.get("mode", "scripted") != "scripted"
        or any(key in settings for key in incompatible)
        or settings.get("skills") != [{"time_s": 0, "skill": "approach_visitor"}]
    ):
        raise ValueError("Planner approach requires one scripted approach_visitor and no incompatible policy")
    if "tracking_start_s" in settings or "visitor" in settings:
        from evaluation.scripts.scenarios import validate_visitor

        visitor = settings.get("visitor")
        if handoff or not isinstance(visitor, dict):
            raise ValueError("Following requires a visitor without a handoff")
        if "approach_arc" in visitor:
            if set(visitor) != {"approach_arc"} or "tracking_start_s" in settings:
                raise ValueError("Visitor arc cannot override keyframes or tracking start")
            validate_arc(visitor["approach_arc"], settings["duration_s"])
        else:
            start = settings.get("tracking_start_s", -1)
            if ("position_xy_m" not in visitor or type(start) not in (int, float)
                    or not 0 <= start < settings["duration_s"]):
                raise ValueError("Following requires a visitor position and tracking_start_s")
            validate_visitor(visitor, settings["duration_s"])
    if handoff:
        checkpoint = settings.get("checkpoint", "")
        relative = Path(checkpoint)
        if relative.parts[:2] != ("motion_models", "outputs") or ".." in relative.parts:
            raise ValueError("Handoff requires a checkpoint under motion_models/outputs")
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

    @property
    def walking(self):
        return self.stop_s is None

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


def measure(physics, tracker, out, settings, handoff=None):
    """Run the navigation feedback loop and persist commands, poses and scores."""
    import numpy as np

    initial = physics.read_state()
    yaw = pelvis_yaw(initial.root_pose[3:7])
    visitor = settings.get("visitor")
    arc = None
    if visitor and "approach_arc" in visitor:
        arc = VisitorArc(visitor["approach_arc"], initial.root_pose[:2], initial.torso_yaw)

        def set_visitor(t):
            x, y, heading = arc.pose(t)
            physics.visitor.set_pose(x_m=x, y_m=y, yaw_rad=heading)

    elif visitor:
        from evaluation.scripts.scenarios import visitor_position_keyframes

        times, xs, ys = np.asarray(visitor_position_keyframes(visitor, settings["duration_s"])).T
        yaw_times, angles = np.asarray(visitor["yaw_keyframes_deg"]).T

        def set_visitor(t):
            physics.visitor.set_pose(x_m=np.interp(t, times, xs), y_m=np.interp(t, times, ys),
                                     yaw_rad=math.radians(np.interp(t, yaw_times, angles)))

    if visitor:
        set_visitor(0.)
        approach = VisitorFollower(yaw, settings["planner_approach"])
    else:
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

    visit = VisitTrace(physics) if settings.get("scene") in POSTER_SCENES else None
    origin_s = initial.physics_time_s

    def observe():
        nonlocal fell
        state = physics.read_state()
        time_s = round(state.physics_time_s - origin_s, 9)
        if not np.isfinite(state.qpos).all() or not np.isfinite(state.root_velocity).all():
            fell = True
            return None, state
        if visit is not None:
            visit.observe(time_s, state)
        target = (state.visitor.x_m, state.visitor.y_m) if visitor else xy
        dx, dy = target - state.root_pose[:2]
        distance = math.hypot(dx, dy)
        if arc is not None:
            arc.observe(time_s, state.root_pose[:2], target)
        floor_bodies = set()
        visitor_contact = False
        for contact in physics.data.contact:
            visitor_contact |= visitor_geom in (contact.geom1, contact.geom2)
            if contact.geom1 == physics.floor:
                floor_bodies.add(physics.model.geom_bodyid[contact.geom2])
            elif contact.geom2 == physics.floor:
                floor_bodies.add(physics.model.geom_bodyid[contact.geom1])
        contact_seen = visitor_contact or bool(floor_bodies - foot_bodies)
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
            "requested_skill": "planner_walk" if approach.walking else "planner_idle",
        }
        if visitor:
            sample["facing_error_deg"] = math.degrees(math.remainder(math.atan2(dy, dx) - state.torso_yaw, math.tau))
        if handoff is not None:
            sample["requested_skill"] = handoff.skill(time_s)
            handoff.observe(sample, state, approach.stop_s is not None)
        for key, value in sample.items():
            rows[key].append(value)
        return sample, state

    def advance_switch():
        physics.step()
        observe()

    sample, state = observe()
    while sample is not None and not fell:
        time_s = sample["time_s"]
        index = round(time_s / physics.dt)
        if index >= count or (handoff is not None and handoff.finished(time_s)):
            break
        try:
            if index % physics.substeps == 0:
                tracker.check_running()
                use_planner = handoff is None or handoff.control(sample, state, advance_switch)
                if use_planner:
                    if handoff is None and index // physics.substeps < 8:
                        tracker.request_planner()
                    if handoff is not None and not commands:
                        approach = Approach(xy, pelvis_yaw(state.root_pose[3:7]), settings["planner_approach"])
                    args = (time_s, state.root_pose[:2], state.root_velocity[:2])
                    if visitor:
                        measured = (state.visitor.x_m, state.visitor.y_m)
                        mode, movement, facing, speed = approach.command(*args, measured, state.torso_yaw)
                    else:
                        mode, movement, facing, speed = approach.command(*args)
                    sample["requested_skill"] = rows["requested_skill"][-1] = (
                        "planner_walk" if mode else "planner_idle"
                    )
                    commands.append([time_s, mode, *movement, *facing, speed])
                    tracker.send_planner_command(mode, movement, facing, speed)
            if visitor:
                set_visitor((index + 1) * physics.dt)
            physics.step()
        except TimeoutError:
            if handoff is None:
                raise
            break
        except RuntimeError as error:
            if not str(error).startswith("Unstable simulated robot at "):
                raise
            fell = True
        sample, state = observe()

    visit_metrics = visit.save(out, fell=fell) if visit is not None else None
    np.savez_compressed(out / "executed_trajectory.npz", **rows, joint_names=physics.names)
    np.savetxt(out / "planner_commands.csv", np.asarray(commands).reshape(-1, 9), delimiter=",",
               header="time_s,mode,move_x,move_y,move_z,face_x,face_y,face_z,speed_m_s", comments="")
    np.savetxt(out / "distance.csv", np.column_stack((rows["time_s"], rows["distance_m"])),
               delimiter=",", header="time_s,distance_m", comments="")
    planner_rows = rows
    if handoff is not None and handoff.planner_s is not None:
        first = round(handoff.planner_s / physics.dt)
        last = len(rows["time_s"]) if handoff.return_s is None else round(handoff.return_s / physics.dt) + 1
        planner_rows = {key: values[first:last] for key, values in rows.items()}
    if visitor:
        from evaluation.scripts.approach_scores import score_tracking

        safe = not fell and not any(rows["collision"])
        if visit_metrics is not None:
            safe = safe and visit_metrics["safety_passed"]
        if arc is not None:
            from evaluation.scripts.approach_scores import score_arc

            metrics = score_arc(rows, arc.start_s, arc.duration, safe=safe, target_m=TARGET_M)
        else:
            metrics = score_tracking(rows, settings["tracking_start_s"], safe=safe, target_m=TARGET_M)
    else:
        metrics = assess(planner_rows, approach.stop_s, fell=fell)
    if any(rows["collision"]) and "collision" not in metrics["failures"]:
        metrics["failures"].append("collision")
        metrics["passed"] = False
    write_json(out / "planner_metrics.json", metrics, indent=2)
    plot_distance(out, rows, metrics)
    return {"samples": len(rows["time_s"]), "nominal_hz": 1 / physics.dt, **metrics}


def plot_distance(out, rows, metrics):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    from evaluation.scripts.approach_scores import DISTANCE_BAND_M

    low, high = DISTANCE_BAND_M if "tracking_start_s" in metrics else (LOW_M, HIGH_M)
    axis.axhspan(low, high, color="tab:green", alpha=0.17, label="Acceptance band")
    axis.plot(rows["time_s"], rows["distance_m"], label="Measured pelvis distance")
    if metrics.get("tracking_start_s") is not None:
        axis.axvline(metrics["tracking_start_s"], color="tab:blue", linestyle="--", label="Tracking starts")
    if metrics.get("stop_command_s") is not None:
        axis.axvline(metrics["stop_command_s"], color="tab:red", linestyle="--", label="First idle command")
    if metrics.get("settled_interval_s") is not None:
        axis.axvspan(*metrics["settled_interval_s"], color="tab:blue", alpha=0.12, label="Terminal settled interval")
    axis.set(xlabel="Simulation time (s)", ylabel="Horizontal distance (m)")
    axis.legend()
    figure.savefig(out / "distance.png", bbox_inches="tight")
