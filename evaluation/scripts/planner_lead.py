"""Closed-loop lead preview in the +Y reception aisle with a scripted visitor."""

from collections import defaultdict
import csv
import hashlib
from itertools import groupby
import math
from pathlib import Path

from common.scripts.workspace import WORKSPACE_ROOT
from data_collection.scripts.near_visitor_teacher import HandoverFrame
from evaluation.scripts.planner_approach import pelvis_yaw
from evaluation.scripts.poster_visit import VisitTrace


STREAM = {"prepare", "beckon", "recover"}


def validate_lead(settings):
    checkpoint = Path(settings.get("checkpoint", ""))
    cfg = settings["planner_lead"]
    if (settings.get("mode", "scripted") != "scripted" or settings.get("capture_only") is not True
            or settings.get("skills") != [{"time_s": 0, "skill": "lead_to_exhibit"}]
            or checkpoint.parts[:2] != ("motion_models", "outputs") or ".." in checkpoint.parts
            or any(key in settings for key in ("planner_approach", "planner_handoff", "standing_hand_policy",
                                               "demonstration_reference", "paired_probe", "pilot", "handshake_demo"))
            or not isinstance(cfg, dict)
            or set(cfg) != {"speed_m_s", "stop_gap_m", "resume_gap_m", "beckon_delay_s"}
            or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in cfg.values())
            or cfg["resume_gap_m"] >= cfg["stop_gap_m"]):
        raise ValueError("Expected a single lead_to_exhibit capture with a checkpoint and ordered gap bounds")


def direction(yaw):
    return [math.cos(yaw), math.sin(yaw), 0.]


class Lead:
    """Only the measured pose and the visitor's current position are available here."""

    def __init__(self, cfg, spot, heading, yaw):
        self.cfg, self.spot, self.heading = cfg, spot, heading
        self.yaw = yaw
        self.phase = "depart"
        self.since = self.last = 0.
        self.events = []
        self.visitor_y = None
        self.forward_speed = 0.
        self.turn_target = yaw

    def enter(self, phase, time):
        self.phase, self.since = phase, time
        self.events.append(dict(phase=phase, time_s=time))
        print(f"Lead {time:.2f}s {phase}", flush=True)

    def update(self, time, xy, visitor, yaw):
        dt = time - self.last
        if self.visitor_y is not None and dt > 0:
            rate = (visitor[1] - self.visitor_y) / dt
            self.forward_speed += (rate - self.forward_speed) * (1 - math.exp(-dt / .25))
        self.visitor_y = visitor[1]
        gap = xy[1] - visitor[1]
        distance = math.dist(self.spot, xy)
        course = math.atan2(self.spot[1] - xy[1], self.spot[0] - xy[0])
        age = time - self.since
        caught = gap <= self.cfg["resume_gap_m"]
        if self.phase in {"depart", "resume"} and age >= 1.4:
            self.enter("walk", time)
        elif self.phase == "walk":
            if gap >= self.cfg["stop_gap_m"]:
                self.turn_target = self.yaw - math.radians(115)
                self.enter("stop", time)
            elif distance < 0.14:
                self.enter("arrive", time)
        elif self.phase == "stop" and age >= 0.7:
            self.enter("look_back", time)
        elif self.phase == "look_back":
            if caught and age >= 2.2:
                self.enter("resume", time)
            elif not caught and self.forward_speed < .08 and age >= self.cfg["beckon_delay_s"]:
                self.enter("prepare", time)
        elif self.phase == "prepare" and age >= 1.2:
            self.enter("recover" if caught or self.forward_speed >= .08 else "beckon", time)
        elif self.phase == "beckon" and age >= 4.8:
            self.enter("recover", time)
        elif self.phase == "recover" and caught and age >= 2.:
            # The streamed gesture can turn farther than the planner look-back.
            self.yaw = yaw
            self.enter("resume", time)

        speed = 0.
        if self.phase == "walk":
            cap = self.cfg["speed_m_s"]
            lag = max(0., gap - (self.cfg["stop_gap_m"] - .25))
            speed = min(cap, max(.24, min(distance * .74, cap - lag)))
        if self.phase == "look_back":
            course = self.turn_target
        elif self.phase == "arrive":
            course = self.heading
        elif self.phase == "stop" or self.phase in STREAM:
            course = self.yaw
        limit = math.radians(78) * (time - self.last)
        self.last = time
        self.yaw += max(-limit, min(limit, math.remainder(course - self.yaw, math.tau)))
        move = direction(course) if speed else [0.] * 3
        return int(speed > 0), move, direction(self.yaw), speed


def native_modes(out):
    with (out / "controller/motion_name.csv").open(newline="") as handle:
        return [mode for mode, _ in groupby(row["motion_name"] for row in csv.DictReader(handle))]


def measure_lead(physics, tracker, out, settings):
    import numpy as np
    import torch

    from evaluation.scripts.scenarios import visitor_position_keyframes
    from motion_models.scripts.standing_hands import load_standing_policy

    checkpoint = WORKSPACE_ROOT / settings["checkpoint"]
    torch.manual_seed(26)
    torch.set_num_threads(1)
    policy = load_standing_policy(checkpoint, physics.names, physics.limits)
    visitor = settings["visitor"]
    times, xs, ys = np.asarray(visitor_position_keyframes(visitor, settings["duration_s"])).T
    yaw_times, angles = np.asarray(visitor["yaw_keyframes_deg"]).T
    visit = VisitTrace(physics)
    initial = physics.read_state()
    lead = Lead(settings["planner_lead"], visit.spot, visit.heading, pelvis_yaw(initial.root_pose[3:7]))
    rows = defaultdict(list)
    fell = False
    speed = 0.
    frame = None
    planner_start = 0.

    def set_visitor(t):
        physics.visitor.set_pose(x_m=np.interp(t, times, xs), y_m=np.interp(t, times, ys),
                                 yaw_rad=math.radians(np.interp(t, yaw_times, angles)))

    def record():
        state = physics.read_state()
        t = round(state.physics_time_s - initial.physics_time_s, 9)
        visit.observe(t, state)
        rows["time_s"].append(t)
        rows["qpos"].append(state.qpos.copy())
        rows["visitor_xy_yaw"].append([state.visitor.x_m, state.visitor.y_m, state.visitor.yaw_rad])
        rows["torso_yaw"].append(state.torso_yaw)
        rows["phase"].append(lead.phase)
        rows["command_speed_m_s"].append(speed)
        rows["pelvis_speed_m_s"].append(math.hypot(*state.root_velocity[:2]))
        rows["right_wrist_height_m"].append(state.wrists["right"][2])
        return t, state

    def advance():
        set_visitor(rows["time_s"][-1] + physics.dt)
        physics.step()
        return record()

    set_visitor(0.)
    t, state = record()
    try:
        while t < settings["duration_s"]:
            if lead.phase == "arrive" and t - lead.since >= 4.:
                break
            tracker.check_running()
            command = lead.update(t, state.root_pose[:2], (state.visitor.x_m, state.visitor.y_m),
                                  pelvis_yaw(state.root_pose[3:7]))
            speed = command[-1]
            if lead.phase in STREAM:
                if frame is not None:
                    tracker.enable_streaming(advance)
                    state = physics.read_state()
                    # Seed the reference history from the standing pose reached in this simulation.
                    for tick in range(policy.warmup_ticks):
                        policy.warmup(tick, state.root_pose, state.joints)
                    frame = None
                reference = policy.step(
                    skill="beckon" if lead.phase == "beckon" else "wait_neutral",
                    joints=state.joints, joint_velocities=state.joint_velocities,
                    root_pose=state.root_pose, root_velocity=state.root_velocity,
                    visitor_xy=(state.visitor.x_m, state.visitor.y_m),
                    torso_yaw=state.torso_yaw, observation_time_s=state.physics_time_s,
                )
                window = reference.trajectory_window(physics.names)
                if window is not None:
                    tracker.send_reference(window)
            else:
                if frame is None:
                    frame = HandoverFrame(pelvis_yaw(state.root_pose[3:7]))
                    planner_start = t
                if t - planner_start < .16:
                    tracker.request_planner()
                tracker.send_planner_command(*frame.command(*command))
            for _ in range(physics.substeps):
                t, state = advance()
    except RuntimeError as error:
        if not str(error).startswith("Unstable simulated robot at "):
            raise
        fell = True

    metrics = visit.save(out, fell=fell)
    np.savez_compressed(out / "executed_trajectory.npz", **rows, joint_names=physics.names)
    return dict(events=lead.events, safety_passed=metrics["safety_passed"],
                peak_gap_m=max(row["pelvis_y_m"] - row["visitor_y_m"] for row in visit.rows),
                final_phase=lead.phase, final_error_m=metrics["final_presentation_error_m"],
                final_heading_error_deg=visit.rows[-1]["presentation_heading_error_deg"],
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
