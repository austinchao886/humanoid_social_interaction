"""Reactive learner-to-teacher intervention and admission of first-step corrections."""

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
    tracker.enable_streaming(physics.step)
    for tick in range(policy.warmup_ticks):
        state = physics.read_state()
        ref = policy.warmup(tick, state.root_pose, state.joints)
        window = ref.trajectory_window(physics.names)
        if window is not None:
            tracker.send_reference(window)
        physics.advance_control_tick()
    return policy


def send_learner(policy, state, physics, tracker):
    ref = policy.step(
        skill="approach_visitor",
        joints=state.joints,
        joint_velocities=state.joint_velocities,
        root_pose=state.root_pose,
        root_velocity=state.root_velocity,
        visitor_xy=(state.visitor.x_m, state.visitor.y_m),
        torso_yaw=state.torso_yaw,
        observation_time_s=state.physics_time_s,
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
    stop = int(np.searchsorted(times, times[first] + config["label_duration_s"]))
    if (
        times[-1] < times[first] + config["label_duration_s"]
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
    minimum = config["step_m"][event["phase"]]
    clip = t <= times[stop - 1]
    contacts = int(np.sum(sim["contact"][clip]))
    accepted = step >= minimum and contacts == 0
    return slice(start, stop), dict(
        behavior_passed=accepted,
        teacher_step_m=step,
        contact_samples=contacts,
        first_teacher_frame=first - start,
        planner_s=float(times[first]),
        **event
    )
