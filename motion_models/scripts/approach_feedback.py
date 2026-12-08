"""Shape frozen approach-policy references using measured visitor and pelvis motion."""

from dataclasses import replace

import numpy as np

from motion_models.scripts.masked_flow import pelvis_angles, wrap


class ApproachFeedback:
    def __init__(self, config, mode, policy, joint_names):
        if mode not in ("lateral", "retreat"):
            raise ValueError("Expected lateral or retreat feedback")
        positive_settings = ["velocity_filter_s"]
        if mode == "retreat":
            positive_settings.extend(("gait_blend_s", "brake_width_m", "target_m", "step_hz"))
        else:
            positive_settings.extend(("yaw_rate_deg_s", "waist_limit_deg"))
        if any(not np.isfinite(config[k]) or config[k] <= 0 for k in positive_settings):
            raise ValueError("Feedback time constants, target, rates and limits must be positive")
        self.cfg = config
        self.mode = mode
        self.neutral = policy.neutral.copy()
        self.limits = policy.limits
        self.warmup = policy.warmup_ticks
        names = list(joint_names)
        self.waist = names.index("waist_yaw_joint")
        self.legs = [
            [
                names.index(f"{side}_{joint}_joint")
                for joint in ("hip_pitch", "knee", "ankle_pitch", "hip_roll", "ankle_roll")
            ]
            for side in ("left", "right")
        ]
        self.columns = [self.waist, 31] if mode == "lateral" else list(range(31))
        self.last_visitor = None
        self.visitor_vel = np.zeros(2)
        self.robot_vel = np.zeros(2)
        self.weight = 1.0
        self.origin = None
        self.turn_weight = 0.0
        self.yaw_bias = 0.0
        self.filtered_error = 0.0
        self.phase = 0.0
        self.stride = 0.0
        self.recovering = False
        self.recovery_weight = 0.0
        self.holding = False
        self.quiet_time = 0.0
        self.recovery_sign = 0.0
        self.published = None
        self.start = None

    def update(self, ref, tick, root, root_velocity, visitor, torso_yaw):
        visitor = np.asarray(visitor)
        alpha = -np.expm1(-0.02 / self.cfg["velocity_filter_s"])
        if self.last_visitor is not None:
            self.visitor_vel += alpha * ((visitor - self.last_visitor) * 50 - self.visitor_vel)
        self.robot_vel += alpha * (root_velocity[:2] - self.robot_vel)
        self.last_visitor = visitor.copy()
        delta = visitor - root[:2]
        gap = max(float(np.linalg.norm(delta)), 0.001)
        unit = delta / gap
        relative = self.visitor_vel - self.robot_vel
        cursor = self.warmup + tick

        if self.mode == "lateral":
            bearing = np.arctan2(delta[1], delta[0])
            error = wrap(bearing - torso_yaw)
            self.filtered_error += alpha * wrap(error - self.filtered_error)
            if self.origin is None:
                self.origin = root[:2].copy()
                self.side_axis = np.array([-unit[1], unit[0]])
            sideways = abs(np.dot(root[:2] - self.origin, self.side_axis))
            self.turn_weight = max(self.turn_weight, np.clip((sideways - 0.04) / 0.18, 0.0, 1.0))
            self.yaw_bias = np.clip(
                self.yaw_bias + self.turn_weight * self.filtered_error * 0.02, -0.55, 0.55
            )
        else:
            self._observe_retreat(gap, unit, relative, alpha)

        publish = ref.future_pose is not None
        if publish:
            plan = ref.future_pose.copy()
            idx = cursor - ref.start_frame
            future = plan[idx:]
            if self.mode == "lateral":
                rate = (unit[0] * relative[1] - unit[1] * relative[0]) / gap
                self._face(future, cursor, root, bearing, error, rate)
            else:
                self._brake(future)
            if self.published is not None:
                self._join(plan, idx, ref.start_frame, cursor)
            self.published = plan
            self.start = ref.start_frame
            self.rates = np.gradient(plan[:, :29], axis=0) * 50
        if self.published is None:
            return ref
        idx = cursor - self.start
        return replace(
            ref,
            pose=self.published[idx].copy(),
            joint_velocity=self.rates[idx].copy(),
            start_frame=self.start,
            future_pose=self.published.copy() if publish else None,
            future_velocity=self.rates.copy() if publish else None,
        )

    def _face(self, future, cursor, root, bearing, error, rate):
        cfg = self.cfg
        lead = np.clip(cfg["yaw_lead_s"] * rate, -0.45, 0.45)
        deadband = np.deg2rad(cfg["yaw_deadband_deg"])
        correction = np.sign(error) * max(0.0, abs(error) - deadband)
        strength = np.clip((abs(error) + abs(lead) - deadband) / np.deg2rad(16.0), 0.0, 1.0)
        goal = bearing + lead + cfg["yaw_gain"] * correction
        reach = np.deg2rad(cfg["yaw_rate_deg_s"]) * np.arange(len(future)) / 50
        base = future[0, 31] if self.published is None else self.published[cursor - self.start, 31]
        commanded = base + np.clip(wrap(goal - base), -reach, reach)
        future[:, 31] += strength * wrap(commanded - future[:, 31])

        pelvis = pelvis_angles(root[3:7])[2]
        limit = np.deg2rad(cfg["waist_limit_deg"])
        waist_goal = np.clip(
            wrap(bearing - pelvis)
            + lead
            + cfg["waist_gain"] * self.filtered_error
            + 0.75 * self.yaw_bias,
            -limit,
            limit,
        )
        future[:, self.waist] += max(strength, self.turn_weight) * (
            waist_goal - future[:, self.waist]
        )

    def _observe_retreat(self, gap, unit, relative, alpha):
        cfg = self.cfg
        projected = gap + cfg["brake_lead_s"] * np.dot(relative, unit)
        target = cfg["target_m"]
        drive = np.clip(
            (target + cfg["brake_buffer_m"] - projected) / cfg["brake_width_m"], 0.0, 1.0
        )
        still = np.linalg.norm(self.visitor_vel) < 0.025
        if not still or abs(gap - target) > 0.095:
            self.holding = False
        elif abs(projected - target) < 0.047 and abs(gap - target) < 0.075:
            self.holding = True
        if self.holding:
            drive = 0.0
        self.weight += -np.expm1(-0.02 / cfg["gait_blend_s"]) * (drive - self.weight)
        speed_goal = np.clip(-np.dot(self.visitor_vel, unit) + 1.4 * (target - gap), -0.20, 0.26)
        measured_back = -np.dot(self.robot_vel, unit)
        demand = np.clip(speed_goal + 0.55 * (speed_goal - measured_back), -0.22, 0.28)
        slow = np.linalg.norm(self.robot_vel) < 0.085
        self.quiet_time = self.quiet_time + 0.02 if still and slow else 0.0
        if not still or self.holding or self.recovery_sign * (target - projected) < 0.045:
            self.recovering = False
        if (
            still
            and self.quiet_time > 0.36
            and abs(gap - target) > 0.09
            and not self.recovering
        ):
            self.recovery_sign = np.sign(target - gap)
            self.recovering = True
        self.recovery_weight += alpha * (float(self.recovering) - self.recovery_weight)
        if self.recovering:
            demand = np.sign(target - projected) * max(abs(demand), 0.115)
        self.stride += alpha * (demand - self.stride)
        self.phase += 0.02 * 2 * np.pi * cfg["step_hz"]

    def _brake(self, future):
        future[:, :31] = self.neutral[:31] + self.weight * (future[:, :31] - self.neutral[:31])
        # A small alternating joint correction can close a residual gap once the visitor stops.
        phase = self.phase + np.arange(len(future)) / 50 * (2 * np.pi * self.cfg["step_hz"])
        strength = self.recovery_weight * np.clip((abs(self.stride) - 0.018) / 0.12, 0.0, 1.0)
        sway = 0.045 * strength * np.sin(phase)
        for side, (hip, knee, ankle, roll, ankle_roll) in enumerate(self.legs):
            theta = phase + side * np.pi
            lift = 0.32 * strength * np.maximum(np.sin(theta), 0.0) ** 2
            thigh = -0.74 * self.recovery_weight * self.stride * np.cos(theta) - 0.52 * lift
            future[:, hip] += thigh
            future[:, knee] += lift
            future[:, ankle] -= thigh + lift
            future[:, roll] += sway
            future[:, ankle_roll] -= sway
        future[:, :29] = np.clip(
            future[:, :29], self.limits[:, 0] + 0.001, self.limits[:, 1] - 0.001
        )

    def _join(self, plan, idx, start, cursor):
        old = self.published[cursor - self.start :]
        n = min(len(old), len(plan) - idx, 9)
        blend = np.linspace(0.0, 1.0, 9)[:n, None]
        blend = blend**2 * (3.0 - 2.0 * blend)
        columns = self.columns
        delta = plan[idx : idx + n, columns] - old[:n, columns]
        if self.mode == "lateral":
            delta[:, -1] = wrap(delta[:, -1])
        plan[idx : idx + n, columns] = old[:n, columns] + blend * delta
        prefix = self.published[start - self.start : cursor - self.start]
        if len(prefix) == idx:
            plan[:idx] = prefix
