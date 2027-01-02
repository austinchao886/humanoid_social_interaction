"""Lead a scripted visitor, alone or between learned invitation and presentation."""

from collections import defaultdict
import copy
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
SEQUENCE = [
    {"time_s": 0, "skill": "invite_to_exhibit"},
    {"time_s": 7, "skill": "lead_to_exhibit"},
    {"after": "settled", "skill": "present_exhibit"},
]


def validate_lead(settings):
    checkpoint = Path(settings.get("checkpoint", ""))
    cfg = settings.get("planner_lead")
    sequence = "exhibit_sequence" in settings
    if sequence and (settings["exhibit_sequence"] not in ("warmup", "direct")
                     or settings.get("duration_s", 0) < 30):
        raise ValueError("Choose a warmup or direct handoff and allow time for the sequence")
    if "reception" in settings:
        from evaluation.scripts.full_reception import validate_reception

        expected = validate_reception(settings)
    else:
        expected = SEQUENCE if sequence else [{"time_s": 0, "skill": "lead_to_exhibit"}]
    if (settings.get("mode", "scripted") != "scripted" or settings.get("capture_only") is not True
            or settings.get("skills") != expected
            or checkpoint.parts[:2] != ("motion_models", "outputs") or ".." in checkpoint.parts
            or any(key in settings for key in ("planner_approach", "planner_handoff", "standing_hand_policy",
                                               "demonstration_reference", "paired_probe", "pilot", "handshake_demo"))
            or not isinstance(cfg, dict)
            or set(cfg) != {"speed_m_s", "stop_gap_m", "resume_gap_m", "beckon_delay_s"}
            or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in cfg.values())
            or cfg["resume_gap_m"] >= cfg["stop_gap_m"]):
        raise ValueError("Expected a lead capture or exhibit sequence with a checkpoint and ordered gap bounds")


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
        self.previous_progress = None
        self.forward_speed = 0.
        self.turn_target = yaw

    def enter(self, phase, time):
        self.phase, self.since = phase, time
        self.events.append(dict(phase=phase, time_s=time))
        print(f"Lead {time:.2f}s {phase}", flush=True)

    @staticmethod
    def along(xy):
        return xy[1]

    def update(self, time, xy, visitor, yaw):
        dt = time - self.last
        progress = self.along(visitor)
        if self.previous_progress is not None and dt > 0:
            rate = (progress - self.previous_progress) / dt
            self.forward_speed += (rate - self.forward_speed) * (1 - math.exp(-dt / .25))
        self.previous_progress = progress
        gap = self.along(xy) - progress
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


class ExhibitSequence(Lead):
    """Run the three skills in the rear exhibit scene, where the aisle points along -X."""

    def __init__(self, cfg, spot, heading, yaw, *, first="invite"):
        super().__init__(cfg, spot, heading, yaw)
        self.invite_start = 0.
        self.enter(first, 0.)
        self.stable_since = None
        self.warming = False

    @staticmethod
    def along(xy):
        return -xy[0]

    def observe(self, t, offset, heading_error, speed, supported):
        if (self.phase != "arrive" or offset > .30 or abs(heading_error) > 22.
                or speed > .14 or not supported):
            self.stable_since = None
        elif self.stable_since is None:
            self.stable_since = t

    def update(self, time, xy, visitor, yaw):
        age = time - self.since
        if self.phase == "invite" and time - self.invite_start >= 5.6:
            self.enter("lower", time)
        elif self.phase == "lower" and time - self.invite_start >= SEQUENCE[1]["time_s"]:
            self.yaw = yaw
            self.enter("depart", time)
        elif self.phase == "arrive" and self.stable_since is not None and time - self.stable_since >= .4:
            self.enter("settle", time)
        elif self.phase == "settle" and age >= .8 and not self.warming:
            self.enter("present", time)
        elif self.phase == "present" and age >= 16.:
            self.enter("finish", time)
        if self.phase in {"invite", "lower", "settle", "present", "finish"}:
            self.last = time
            return None
        return super().update(time, xy, visitor, yaw)


def both_feet_supported(physics):
    contacts = set()
    for contact in physics.data.contact:
        if physics.floor in (contact.geom1, contact.geom2):
            other = contact.geom2 if contact.geom1 == physics.floor else contact.geom1
            contacts.add(physics.model.geom_bodyid[other])
    return physics.feet <= contacts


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
    sequence = settings.get("exhibit_sequence")
    if sequence:
        template = copy.deepcopy(policy)
        for tick in range(policy.warmup_ticks):
            state = physics.read_state()
            window = policy.warmup(tick, state.root_pose, state.joints).trajectory_window(physics.names)
            if window is not None:
                tracker.send_reference(window)
            physics.advance_control_tick()
    initial = physics.read_state()
    reception = "reception" in settings
    yaw = pelvis_yaw(initial.root_pose[3:7])
    skills = {"invite": "invite_to_exhibit", "present": "present_exhibit", "beckon": "beckon"}
    if reception:
        from evaluation.scripts.full_reception import Reception, STANDING

        lead = Reception(settings, visit.spot, visit.heading, yaw)
        skills.update(STANDING)
        exit_t, exit_x, exit_y = np.asarray(visitor["departure_keyframes_m"]).T
        exit_yaw_t, exit_angles = np.asarray(visitor["departure_yaw_deg"]).T
    else:
        controller = ExhibitSequence if sequence else Lead
        lead = controller(settings["planner_lead"], visit.spot, visit.heading, yaw)
    rows = defaultdict(list)
    fell = False
    speed = 0.
    frame = None
    planner_start = 0.
    warmup_tick = 0

    def set_visitor(t):
        if reception and lead.goodbye_start is not None:
            t -= lead.goodbye_start
            physics.visitor.set_pose(x_m=np.interp(t, exit_t, exit_x), y_m=np.interp(t, exit_t, exit_y),
                                     yaw_rad=math.radians(np.interp(t, exit_yaw_t, exit_angles)))
        else:
            if reception:
                t = 0. if lead.invite_start is None else t - lead.invite_start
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
        if reception:
            rows["joints"].append(state.joints.copy())
            rows["wrist_height_m"].append([state.wrists[s][2] for s in ("left", "right")])
        if sequence:
            supported = both_feet_supported(physics)
            rows["both_feet_supported"].append(supported)
            for side in ("left", "right"):
                local = (state.wrists[side] - state.torso_position) @ state.torso_rotation
                rows[side + "_wrist_xyz_torso_m"].append(local)
            row = visit.rows[-1]
            lead.observe(t, row["presentation_error_m"], row["presentation_heading_error_deg"],
                         rows["pelvis_speed_m_s"][-1], supported)
        return t, state

    def advance():
        set_visitor(rows["time_s"][-1] + physics.dt)
        physics.step()
        return record()

    set_visitor(0.)
    t, state = record()
    try:
        while t < settings["duration_s"]:
            last_phase = "end" if reception else "finish"
            if (lead.phase == last_phase and t - lead.since >= 2.) or (
                    not sequence and lead.phase == "arrive" and t - lead.since >= 4.):
                break
            tracker.check_running()
            yaw = pelvis_yaw(state.root_pose[3:7])
            if reception:
                command = lead.control(t, state, yaw, rows["both_feet_supported"][-1])
            else:
                command = lead.update(t, state.root_pose[:2], (state.visitor.x_m, state.visitor.y_m), yaw)
            speed = command[-1] if command else 0.
            if command is None or lead.phase in STREAM:
                if frame is not None:
                    tracker.enable_streaming(advance)
                    if sequence:
                        policy = copy.deepcopy(template)
                    state = physics.read_state()
                    if lead.phase in {"ready", "settle"} and sequence == "warmup":
                        warmup_tick = 0
                        lead.warming = True
                    else:
                        # Direct handoff seeds history without playing the initialization windows.
                        for tick in range(policy.warmup_ticks):
                            policy.warmup(tick, state.root_pose, state.joints)
                    frame = None
                if sequence and lead.warming:
                    reference = policy.warmup(warmup_tick, state.root_pose, state.joints)
                    warmup_tick += 1
                    lead.warming = warmup_tick < policy.warmup_ticks
                else:
                    reference = policy.step(
                        skill=skills.get(lead.phase, "wait_neutral"),
                        exhibit_xy=visit.target[:2],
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
                peak_gap_m=max(lead.along(q) - lead.along(v)
                               for q, v in zip(rows["qpos"], rows["visitor_xy_yaw"], strict=True)),
                final_phase=lead.phase, final_error_m=metrics["final_presentation_error_m"],
                final_heading_error_deg=visit.rows[-1]["presentation_heading_error_deg"],
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
