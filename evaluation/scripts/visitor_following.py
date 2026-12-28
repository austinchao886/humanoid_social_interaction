"""Closed-loop visitor tracking for the native SONIC planner."""

import math

from data_collection.scripts.near_visitor_teacher import HandoverFrame


TARGET_M = 0.90


class VisitorFollower:
    """Estimate motion from successive measurements in the world frame."""

    def __init__(self, yaw, cfg):
        self.frame = HandoverFrame(yaw)
        self.cfg = cfg
        self.previous = None
        self.visitor_velocity = (0., 0.)
        self.robot_velocity = (0., 0.)
        self.direction = 0
        self.issued_at = -math.inf
        self.last_command = None

    @property
    def walking(self):
        return self.direction != 0

    def command(self, time_s, xy, velocity, visitor, torso_yaw):
        """Return a planner command using only this and earlier measurements."""
        if self.previous is not None:
            last_time, last_visitor = self.previous
            dt = time_s - last_time
            if dt <= 0:
                raise ValueError("Measurements must advance in time")
            alpha = 1 - math.exp(-dt / 0.08)
            self.visitor_velocity = tuple(
                old + alpha * ((now - before) / dt - old)
                for old, now, before in zip(self.visitor_velocity, visitor, last_visitor)
            )
            # Smooth the pelvis oscillation within a step before predicting braking.
            weight = 1 - math.exp(-dt / 0.20)
            self.robot_velocity = tuple(
                old + weight * (now - old) for old, now in zip(self.robot_velocity, velocity)
            )
        self.previous = time_s, tuple(visitor)
        dx, dy = visitor[0] - xy[0], visitor[1] - xy[1]
        distance = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx) if distance > 1e-6 else torso_yaw
        ux, uy = math.cos(bearing), math.sin(bearing)
        vx, vy = self.visitor_velocity
        rx, ry = self.robot_velocity
        radial = vx * ux + vy * uy
        rate = (vx - rx) * ux + (vy - ry) * uy
        # SONIC finishes the current step after an idle command. Limit catch-up
        # speed near the visitor and brake using the relative closing rate.
        horizon = self.cfg["braking_horizon_s"]
        gain = self.cfg["distance_gain_s_inv"]
        gap = distance - TARGET_M
        demand = radial + gain * (gap + horizon * rate)
        buffer = self.cfg["stop_buffer_m"] * gain
        threshold = buffer if self.walking else 2 * buffer
        if abs(radial) > .06 and demand * radial > 0:
            threshold = min(threshold, .05)
        direction = 0
        if abs(demand) > threshold:
            direction = 1 if demand > 0 else -1
        # Hold through pelvis sway, but respond immediately to stops and reversals.
        if direction == self.direction and time_s - self.issued_at < .18 - 1e-8:
            return self.last_command
        self.direction = direction
        self.issued_at = time_s

        angular_rate = ((vy - ry) * ux - (vx - rx) * uy) / max(distance, 0.3)
        heading = bearing + 0.30 * angular_rate + 0.24 * math.remainder(bearing - torso_yaw, math.tau)
        face = [math.cos(heading), math.sin(heading), 0.]
        if self.walking:
            speed = max(self.cfg["min_speed_m_s"], min(abs(demand), self.cfg["max_speed_m_s"]))
            self.last_command = self.frame.command(1, [direction * ux, direction * uy, 0.], face, speed)
        else:
            self.last_command = self.frame.command(0, [0., 0., 0.], face, 0.)
        return self.last_command
