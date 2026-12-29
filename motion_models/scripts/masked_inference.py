"""Stateful 50 Hz Motion Model. Supplies pre-SONIC joint/pelvis references from live G1 state."""
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
import torch

from motion_models.scripts.flow_network import IntentArm, whole_body_policy
from motion_models.scripts.masked_flow import (
    HISTORY, KNOTS, LABELS, conditioning_at, masked_frames, measured_xy_velocity,
    observation_masks, pelvis_angles, wrap,
)

# Runtime commands share the checkpoint's existing labels and numeric IDs (slot 77).
GESTURE_ALIASES = {"wave_goodbye": "wave_greet"}


def model_skill(skill):
    return GESTURE_ALIASES.get(skill, skill)


@dataclass
class Reference:
    pose: np.ndarray             # 29 MuJoCo-order joints, then world pelvis roll/pitch/yaw.
    joint_velocity: np.ndarray
    start_frame: int
    future_pose: np.ndarray | None
    future_velocity: np.ndarray | None

    def trajectory_window(self, joint_names):
        """Return a timed, named joint trajectory when this tick produces a plan."""
        if self.future_pose is None:
            return None

        world_rpy = self.future_pose[:, 29:32]
        xyzw = Rotation.from_euler("xyz", world_rpy).as_quat()
        return {
            "joint_names": joint_names,
            "joint_pos_rad": self.future_pose[:, :29],
            "joint_vel_rad_s": self.future_velocity,
            "root_quat_wxyz": xyzw[:, [3, 0, 1, 2]],
            "first_frame": self.start_frame,
        }


class MaskedReferencePolicy:
    warmup_ticks = 175

    def __init__(self, checkpoint, joint_names, joint_limits, first_skill="wave_greet", *, model_heading_skills=()):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        spec = state.get("masked_policy", {})
        if list(joint_names) != state.get("joint_names"):
            raise ValueError("Incompatible masked policy or G1 joint order")
        self.masks = observation_masks(spec.get("masks"), spec.get("version"))
        for alias, source in GESTURE_ALIASES.items():
            if source in self.masks:
                self.masks[alias] = self.masks[source]
        self.heading_step = np.deg2rad(spec["heading_rate_deg_s"]) / 50
        self.flow = whole_body_policy(state)
        self.arm = IntentArm(state["intent_arm"]["neutral"])
        self.arm.load_state_dict(state["intent_arm"])
        self.arm.eval()
        self.mx, self.sx, self.my, self.sy = [state[key].numpy() for key in ("mean_x", "std_x", "mean_y", "std_y")]
        self.neutral = state["initial_pose"].numpy().astype(float)
        self.limits = np.asarray(joint_limits)
        if self.limits.shape != (29, 2):
            raise ValueError("Provide 29 joint limits in checkpoint order")
        limits = state["reference_processing"]
        self.step_limit = np.r_[np.full(15, limits["body_step_rad"]), np.full(14, limits["arm_step_rad"])]
        self.model_heading_skills = frozenset(model_skill(skill) for skill in model_heading_skills)
        if not self.model_heading_skills.issubset(self.masks):
            raise ValueError("Model heading requires skills supported by the checkpoint")
        self.direct_model_yaw = False
        self.yaw_trace = None
        self.reset(first_skill)

    @property
    def latest_observation(self):
        """Return the latest unnormalized, masked observation passed to the policy history."""
        return self.history[-1].copy()

    def reset(self, first_skill="wave_greet"):
        if first_skill not in self.masks:
            raise ValueError(f"Checkpoint does not support {first_skill}")
        self.previous_visitor_xy = None
        self.previous_time_s = None
        self.active_skill = first_skill
        self.timeline = [{"time_s": 0., "intent": LABELS[model_skill(first_skill)]}]
        self.history = deque(maxlen=25)
        self.frame = -1
        self.plan = None
        self.plan_start = 0
        self.last_pose = None
        self.start_pose = None

    def set_skill(self, skill, seconds):
        if skill not in self.masks:
            raise ValueError(f"Checkpoint does not support {skill}")
        label = LABELS[model_skill(skill)]
        latest = self.timeline[-1]
        if label == latest["intent"]:
            # Change the reported command without restarting the current wave.
            self.active_skill = skill
            return True
        if seconds < latest["time_s"] or (len(self.timeline) > 1 and seconds - latest["time_s"] < .92):
            return False
        if self.masks[self.active_skill] != self.masks[skill]:
            self.history.clear()
        self.timeline.append({"time_s": seconds, "intent": label})
        self.active_skill = skill
        return True

    def warmup(self, tick, root_pose, joints):
        """Generate one initialization reference before the first live skill observation."""
        if not 0 <= tick < self.warmup_ticks:
            raise ValueError(f"Warmup tick must be in [0, {self.warmup_ticks})")
        if self.start_pose is None:
            self.start_pose = np.r_[joints, pelvis_angles(root_pose[3:7])]
        if tick % 10 == 0:
            self.plan_start = max(0, tick - 2)
            phase = np.clip(np.arange(self.plan_start, tick + 61) / 140., 0., 1.)
            weight = (phase**2 * (3. - 2. * phase))[:, None]
            neutral = self.neutral.copy()
            neutral[31] = self.start_pose[31]
            self.plan = self.start_pose + weight * (neutral - self.start_pose)
            self.rates = np.gradient(self.plan[:, :29], axis=0) * 50
        offset = tick - self.plan_start
        return Reference(self.plan[offset].copy(), self.rates[offset].copy(), self.plan_start,
                         self.plan.copy() if tick % 10 == 0 else None, self.rates.copy() if tick % 10 == 0 else None)

    @torch.inference_mode()
    def _replan(self, cursor, joints, root, visitor_xy, torso_yaw):
        history = np.asarray(self.history)
        context = history[np.maximum(len(history) - 1 + HISTORY, 0)]
        history_tensor = torch.from_numpy(((context - self.mx) / self.sx)[None]).float()
        knots = self.flow.sample(history_tensor)[0].numpy() * self.sy + self.my
        anchor = np.r_[joints, pelvis_angles(root[3:7])]
        previous = self.plan[cursor-self.plan_start:, :] if self.plan is not None else None
        heading_anchor = previous[0, 31] if previous is not None else anchor[31]
        anchor[31] = heading_anchor + wrap(anchor[31] - heading_anchor)
        knots[:, 31] += anchor[31]
        samples = np.arange(61)
        plan = PchipInterpolator(np.r_[0, KNOTS], np.vstack((anchor, knots)), axis=0)(samples)
        if self.yaw_trace is not None:
            self.yaw_trace.prediction(self.frame, anchor[31], knots[:, 31], plan)
        times = (self.frame + samples) / 50.
        if self.active_skill != "approach_visitor":
            plan[:, 15:29] = self.arm(torch.from_numpy(conditioning_at(times, self.timeline))).numpy()
        if previous is not None:
            weight = np.clip((np.arange(len(previous)) - 1) / 8., 0., 1.)
            weight = (weight**2 * (3. - 2. * weight))[:, None]
            plan[:len(previous)] = previous * (1. - weight) + plan[:len(previous)] * weight
        plan[:, :29] = np.clip(plan[:, :29], self.limits[:, 0] + .001, self.limits[:, 1] - .001)
        if self.last_pose is not None:
            last_arm = self.last_pose[15:29]
            plan[0, 15:29] = last_arm + np.clip(plan[0, 15:29] - last_arm, -self.step_limit[15:], self.step_limit[15:])
        for index in range(1, len(plan)):
            last = plan[index-1, :29]
            plan[index, :29] = last + np.clip(plan[index, :29] - last, -self.step_limit, self.step_limit)
        if not self.direct_model_yaw and model_skill(self.active_skill) not in self.model_heading_skills:
            offset = visitor_xy - root[:2]
            bearing = np.arctan2(offset[1], offset[0])
            goal_yaw = pelvis_angles(root[3:7])[2] + wrap(bearing - torso_yaw)
            reach = samples * self.heading_step
            plan[:, 31] = heading_anchor + np.clip(wrap(goal_yaw - heading_anchor), -reach, reach)
        prefix = self.plan[cursor - 4 - self.plan_start:cursor - self.plan_start] if self.plan is not None else plan[:0]
        self.plan_start = cursor - len(prefix)
        self.plan = np.vstack((prefix, plan))
        self.rates = np.gradient(self.plan[:, :29], axis=0) * 50

    def step(self, *, skill, joints, joint_velocities, root_pose, root_velocity, visitor_xy, torso_yaw,
             observation_time_s=None, allow_replan=True):
        """Observe one tick. On publication, predict or send the remainder of the cached plan."""
        if skill not in self.masks:
            raise ValueError(f"Checkpoint does not support {skill}")
        seconds = (self.frame + 1) / 50.
        visitor = np.asarray(visitor_xy)
        stamp = seconds if observation_time_s is None else observation_time_s
        if not np.isfinite(stamp):
            raise ValueError("Visitor timestamp must be finite")
        dt = None if self.previous_time_s is None else stamp - self.previous_time_s
        velocity = measured_xy_velocity(visitor, self.previous_visitor_xy, dt)
        self.frame += 1
        if self.frame == 0:
            self.timeline = [{"time_s": 0., "intent": LABELS[model_skill(skill)]}]
        self.set_skill(skill, seconds)
        root = np.asarray(root_pose)
        frame = masked_frames(np.asarray(joints), np.asarray(joint_velocities), root, np.asarray(root_velocity),
                              visitor, seconds, conditioning_at(seconds, self.timeline), self.mx, self.masks[self.active_skill],
                              visitor_velocity_xy=velocity)
        self.previous_visitor_xy = visitor.copy()
        self.previous_time_s = stamp
        self.history.append(frame)
        cursor = self.frame + self.warmup_ticks
        publish = self.frame % 10 == 0
        if publish:
            if allow_replan:
                self._replan(cursor, joints, root, visitor, torso_yaw)
            elif self.plan is None or cursor + 10 >= self.plan_start + len(self.plan):
                raise ValueError("Need a cached plan covering the next publication interval")
        offset = cursor - self.plan_start
        self.last_pose = self.plan[offset].copy()
        start = max(self.plan_start, cursor - 2)
        first = start - self.plan_start
        return Reference(self.last_pose.copy(), self.rates[offset].copy(), start,
                         self.plan[first:].copy() if publish else None, self.rates[first:].copy() if publish else None)
