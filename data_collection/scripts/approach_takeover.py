"""Reactive learner-to-teacher intervention and admission of first-step corrections."""

from collections import deque

import numpy as np


class StallDetector:
    def __init__(self, config, phase):
        self.config = config
        self.phase = phase
        self.start = None
        self.trigger = None

    def update(self, time, pelvis_xy, requested_phase, direction):
        if self.trigger is not None:
            return
        if requested_phase != self.phase:
            self.start = None
            return
        if self.start is None:
            self.start = (time, pelvis_xy.copy(), np.asarray(direction).copy())
        onset, origin, axis = self.start
        elapsed = time - onset
        progress = float((pelvis_xy - origin) @ axis)
        if elapsed >= self.config["stall_window_s"]:
            if progress < self.config["stall_progress_m"]:
                self.trigger = dict(
                    request_s=round(time, 6),
                    onset_s=onset,
                    phase=self.phase,
                    pre_progress_m=progress,
                    axis=axis.tolist(),
                )
            else:
                self.start = None


class ForwardStall:
    """Arm on closing motion and transfer after sustained slowing while still far away."""

    def __init__(self, config):
        self.config = config
        self.samples = deque()
        self.origin = None
        self.armed = False
        self.trigger = None

    def update(self, time, pelvis, visitor, *, eligible=True):
        if self.trigger is not None:
            return
        offset = visitor - pelvis
        gap = float(np.linalg.norm(offset))
        if self.origin is None:
            self.origin = gap
        self.samples.append((time, gap))
        window = self.config["speed_window_s"]
        while len(self.samples) > 1 and self.samples[1][0] <= time - window:
            self.samples.popleft()
        elapsed = time - self.samples[0][0]
        if elapsed < window - 1e-8:
            return
        speed = (self.samples[0][1] - gap) / elapsed
        travel = self.origin - gap
        if travel >= self.config["min_travel_m"] and speed >= self.config["moving_m_s"]:
            self.armed = True
        elif (eligible and self.armed and travel >= self.config["min_travel_m"]
              and gap > self.config["far_gap_m"]
              and self.config.get("minimum_closing_speed_m_s", -np.inf) <= speed <= self.config["slowing_m_s"]):
            self.trigger = dict(request_s=round(time, 6), phase="forward", request_gap_m=gap,
                                pre_progress_m=travel, pre_speed_m_s=speed, axis=(offset/gap).tolist())


class MidrangeLandings:
    """Track real support changes without mutating the running simulation."""

    def __init__(self, model, axis):
        import mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        self.axis = axis / np.linalg.norm(axis)
        self.floor = model.geom("floor").id
        self.feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.planted = [None, None]
        self.lift = [None, None]
        self.previous = None
        self.streak = 0
        self.landings = []

    def observe(self, seconds, pose):
        import mujoco
        self.data.qpos[:] = pose
        mujoco.mj_fwdPosition(self.model, self.data)
        grounded = set()
        for pair in self.data.contact:
            if self.floor in (pair.geom1, pair.geom2):
                other = pair.geom2 if pair.geom1 == self.floor else pair.geom1
                grounded.add(self.model.geom_bodyid[other])
        for side, body in enumerate(self.feet):
            if body not in grounded:
                if self.lift[side] is None:
                    self.lift[side] = seconds
                continue
            position = float(self.data.xpos[body, :2] @ self.axis)
            if self.lift[side] is not None and self.planted[side] is not None and seconds-self.lift[side] >= .04:
                advance = position - self.planted[side]
                if advance >= .03:
                    continues = self.previous is not None and side != self.previous[0] and seconds-self.previous[1] <= 2.
                    self.streak = self.streak+1 if continues else 1
                    self.landings.append(dict(time_s=float(seconds), side=("left","right")[side], forward_m=advance))
                    self.previous = side,seconds
                else:
                    self.streak = 0
                    self.previous = None
            self.planted[side] = position
            self.lift[side] = None

    def ready(self, gap, limits, minimum_sequence=2):
        return limits[0] <= gap <= limits[1] and 2 <= len(self.landings) <= 3 and self.streak >= minimum_sequence


class BrakeDetector:
    """Transfer a moving learner near the desired gap so the planner finishes the retreat."""

    def __init__(self, config):
        self.config = config
        self.trigger = None

    def update(self, time, origin, pelvis, visitor, direction, velocity):
        if self.trigger is not None:
            return
        progress = float((pelvis - origin) @ direction)
        speed = float(velocity @ direction)
        gap = float(np.linalg.norm(visitor - pelvis))
        near = abs(gap - self.config["target_m"]) <= self.config["capture_tolerance_m"]
        if (
            near
            and progress >= self.config["min_travel_m"]
            and speed >= self.config["min_back_speed_m_s"]
        ):
            self.trigger = dict(
                request_s=round(time, 6),
                phase="brake",
                axis=direction.tolist(),
                pre_progress_m=progress,
                pre_speed_m_s=speed,
                request_gap_m=gap,
            )


def load_learner(cfg, physics, tracker):
    import hashlib
    from pathlib import Path

    import torch
    from motion_models.scripts.masked_inference import MaskedReferencePolicy

    if hashlib.sha256(Path(cfg["checkpoint"]).read_bytes()).hexdigest() != cfg["checkpoint_sha256"]:
        raise ValueError("Learner checkpoint changed after resolving capture settings")
    torch.manual_seed(26)
    torch.set_num_threads(1)
    policy = MaskedReferencePolicy(
        cfg["checkpoint"], physics.names, physics.limits, "approach_visitor"
    )
    policy.direct_model_yaw = cfg.get("direct_model_yaw", False)
    tracker.enable_streaming(physics.step)
    for tick in range(policy.warmup_ticks):
        state = physics.read_state()
        ref = policy.warmup(tick, state.root_pose, state.joints)
        window = ref.trajectory_window(physics.names)
        if window is not None:
            tracker.send_reference(window)
        physics.advance_control_tick()
    return policy


def send_learner(policy, state, physics, tracker, *, allow_replan=True):
    ref = policy.step(
        skill="approach_visitor",
        joints=state.joints,
        joint_velocities=state.joint_velocities,
        root_pose=state.root_pose,
        root_velocity=state.root_velocity,
        visitor_xy=(state.visitor.x_m, state.visitor.y_m),
        torso_yaw=state.torso_yaw,
        observation_time_s=state.physics_time_s,
        allow_replan=allow_replan,
    )
    window = ref.trajectory_window(physics.names)
    if window is not None:
        tracker.send_reference(window)


def correction_segment(sim, times, modes, event, config):
    """Keep real measured context, then one uninterrupted run of confirmed expert targets."""
    requested = event["request_s"]
    if np.any(np.diff(times) <= 0):
        raise ValueError("Native packet times must increase before slicing")
    after = np.flatnonzero((times >= requested - 1e-6) & (modes == "planner_motion"))
    if not len(after):
        raise ValueError("No confirmed planner packet following transfer")
    first = int(after[0])
    start = int(np.searchsorted(times, requested - config["history_s"]))
    label_end = config.get("label_until_s", times[first] + config["label_duration_s"])
    stop = int(np.searchsorted(times, label_end))
    if (
        times[-1] < label_end
        or first <= start
        or not np.all(modes[start:first][times[start:first] < requested - 0.04] == "streamed")
        or np.sum((times[start:first] < requested) & (modes[start:first] == "streamed")) < 24
        or not np.all(modes[first:stop] == "planner_motion")
    ):
        raise ValueError("Incomplete learner history or discontinuous planner labels")
    t = sim["time_s"]
    xy = sim["qpos"][:, :2]
    axis = np.asarray(event["axis"])
    progress = xy @ axis
    during = (t >= times[first]) & (t <= times[first] + config["teacher_step_window_s"])
    step = float(progress[during].max() - np.interp(requested, t, progress))
    clip = t <= times[stop - 1]
    contacts = int(np.sum(sim["contact"][clip]))
    if event["phase"] in ("brake", "forward"):
        final = clip & (t >= times[stop - 1] - 2.0)
        pelvis = xy[final]
        gap = np.linalg.norm(sim["visitor_xy_yaw"][final, :2] - pelvis, axis=1)
        drift = float(np.linalg.norm(pelvis - pelvis[0], axis=1).max())
        # A trailing 0.4-s velocity average separates actual settling from gait oscillation.
        previous = np.column_stack([np.interp(t[final] - 0.4, t, xy[:, i]) for i in range(2)])
        still_speed = float(np.percentile(np.linalg.norm(pelvis - previous, axis=1) / 0.4, 95))
        stable = (
            np.all(np.abs(gap - config["target_m"]) <= 0.10)
            and drift <= 0.05
            and still_speed <= config["settled_speed_m_s"]
        )
        details = dict(
            final_gap_m=float(gap[-1]), final_2s_drift_m=drift, final_speed_p95_m_s=still_speed
        )
        if event["phase"] == "forward":
            stable = stable and step >= config["teacher_progress_m"]
            details["teacher_step_m"] = step
            if "handoff_range_m" in config:
                delta = sim["visitor_xy_yaw"][:, :2] - xy
                angles = np.arctan2(delta[:,1], delta[:,0]) - sim["torso_yaw"]
                facing = np.abs(np.rad2deg(np.arctan2(np.sin(angles),np.cos(angles))))
                band = np.flatnonzero((t >= times[first]) & (np.abs(np.linalg.norm(delta,axis=1)-config["target_m"]) <= .1))
                if not len(band):
                    raise ValueError("Teacher never reached the target band")
                settled_facing = float(np.percentile(facing[final],95))
                tracking_facing = float(np.percentile(facing[clip & (t >= t[band[0]])],95))
                details.update(settled_facing_p95_deg=settled_facing, in_range_phase_facing_p95_deg=tracking_facing)
                stable = stable and max(settled_facing,tracking_facing) <= config["facing_limit_deg"]
    else:
        stable = step >= config["step_m"][event["phase"]]
        details = dict(teacher_step_m=step)
    return slice(start, stop), dict(
        behavior_passed=bool(stable and contacts == 0),
        contact_samples=contacts,
        first_teacher_frame=first - start,
        planner_s=float(times[first]),
        **details,
        **event
    )
