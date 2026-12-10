"""Schedule a learned wave and a measured handshake reference on one SONIC clock."""

import hashlib

import numpy as np

from common.scripts.workspace import WORKSPACE_ROOT
from motion_models.scripts.masked_flow import masked_frames, measured_xy_velocity
from motion_models.scripts.masked_inference import Reference
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ


DEMO_MASK = ("robot_state", "visitor_relative_xy", "visitor_velocity_xy")


def blend_fraction(frames, duration):
    x = np.clip(frames / duration, 0., 1.)
    return (x**3 * (10. - 15. * x + 6. * x**2))[:, None]


class HandshakeSequence:
    yaw_trace = None

    def __init__(self, wave, names, settings):
        self.continuous_teacher = settings.get("continuous_teacher", False)
        self.gesture_skill = "wave_greet"
        self.wave = wave
        self.warmup_ticks = wave.warmup_ticks
        path = WORKSPACE_ROOT / settings["trajectory"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != settings["sha256"]:
            raise ValueError("Handshake demonstration digest differs")
        demo = np.genfromtxt(path, names=True, delimiter=",")
        self.times = demo["time_s"]
        arms = demo.dtype.names[1:]
        self.arm_indices = [list(names).index(name) for name in arms]
        self.angles = np.column_stack([demo[name] for name in arms])
        if len(arms) != 7 or not np.isfinite(self.angles).all() or not np.allclose(np.diff(self.times), 1 / CONTROL_HZ):
            raise ValueError("Expected seven named 50 Hz demonstration joint tracks")
        self.intervals = {"offer_handshake": settings["offer_source_s"], "retract_hand": settings["retract_source_s"]}
        for start, end in self.intervals.values():
            if not self.times[0] <= start < end <= self.times[-1]:
                raise ValueError("Handshake source interval exceeds the demonstration")
        self.blend_ticks = settings["blend_s"] * CONTROL_HZ
        if not 0 < self.blend_ticks <= 50:
            raise ValueError("Handoff must fit within the previous published horizon")
        self.tick = -1
        self.active_skill = None
        self.plan = None
        self.handoff = None
        self.previous_visitor = None
        self.previous_stamp = None

    def warmup(self, tick, root, joints):
        reference = self.wave.warmup(tick, root, joints)
        self.neutral = reference.pose.copy()
        return reference

    def _demo_plan(self, frames):
        result = np.tile(self.neutral, (len(frames), 1))
        if self.active_skill in self.intervals:
            start, stop = self.intervals[self.active_skill]
            times = np.clip(start + (frames - self.onset) / CONTROL_HZ, start, stop)
            result[:, self.arm_indices] = np.column_stack(
                [np.interp(times, self.times, channel) for channel in self.angles.T])
        return result

    def step(self, *, skill, **state):
        self.tick += 1
        if skill != self.active_skill:
            self.onset = self.tick
            self.active_skill = skill
            self.handoff = (self.first, self.plan) if self.plan is not None else None
        live_wave = skill in ("wave_greet", "beckon")
        if live_wave:
            self.gesture_skill = skill
        visitor = np.asarray(state["visitor_xy"])
        stamp = state["observation_time_s"]
        # Prepare the checkpoint on real standing measurements during the initial hold.
        self.wave_observation = None
        if self.continuous_teacher or live_wave or (self.onset == 0 and skill == "wait_neutral"):
            wave = self.wave.step(skill=self.gesture_skill, **state)
            self.wave_observation = self.wave.latest_observation
        if live_wave:
            self.observation = self.wave_observation
        else:
            velocity = measured_xy_velocity(visitor, self.previous_visitor,
                                            None if self.previous_stamp is None else stamp - self.previous_stamp)
            self.observation = masked_frames(state["joints"], state["joint_velocities"], state["root_pose"],
                                             state["root_velocity"], visitor, self.tick / CONTROL_HZ,
                                             None, self.wave.mx, DEMO_MASK, visitor_velocity_xy=velocity)
        self.previous_visitor, self.previous_stamp = visitor.copy(), stamp
        publish = self.tick % 10 == 0
        if publish:
            first = max(0, self.tick - 2)
            frames = np.arange(first, self.tick + 61)
            if live_wave:
                indices = frames + self.warmup_ticks - wave.start_frame
                if wave.future_pose is None or indices.min() < 0 or indices.max() >= len(wave.future_pose):
                    raise ValueError("Wave model did not publish a complete reference window")
                plan = wave.future_pose[indices].copy()
            else:
                plan = self._demo_plan(frames)
            if self.handoff is not None and first < self.onset + self.blend_ticks:
                old_first, old = self.handoff
                old_indices = np.clip(frames - old_first, 0, len(old) - 1)
                weight = blend_fraction(frames - self.onset, self.blend_ticks)
                plan = (1. - weight) * old[old_indices] + weight * plan
            self.plan, self.first = plan, first
            self.rates = np.gradient(plan[:, :29], axis=0) * CONTROL_HZ
        i = self.tick - self.first
        return Reference(self.plan[i], self.rates[i], self.first + self.warmup_ticks,
                         self.plan if publish else None, self.rates if publish else None)
