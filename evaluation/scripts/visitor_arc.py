"""A scripted walk-in followed by an arc about a fixed, measured pivot."""

import math

from evaluation.scripts.visitor_following import TARGET_M


def validate_arc(config, duration_s):
    fields = {"bearing_deg", "start_m", "speed_m_s", "sweep_deg", "arc_s"}
    if (not isinstance(config, dict) or set(config) != fields
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in config.values())):
        raise ValueError("Visitor arc requires finite bearing, start, speed, sweep and duration")
    if not (-180 <= config["bearing_deg"] <= 180 and 0 < abs(config["sweep_deg"]) <= 180
            and config["start_m"] > TARGET_M and config["speed_m_s"] > 0
            and 0 < config["arc_s"] < duration_s):
        raise ValueError("Invalid visitor arc geometry or timing")


class VisitorArc:
    """Approach the initial pelvis on a line, then pivot once at the first crossing."""

    def __init__(self, config, origin, torso_yaw):
        self.origin = tuple(origin)
        self.direction = torso_yaw + math.radians(config["bearing_deg"])
        self.start_m = config["start_m"]
        self.speed = config["speed_m_s"]
        self.sweep = math.radians(config["sweep_deg"])
        self.duration = config["arc_s"]
        self.start_s = None

    def observe(self, time_s, pelvis, visitor):
        if self.start_s is not None:
            return
        dx, dy = visitor[0] - pelvis[0], visitor[1] - pelvis[1]
        radius = math.hypot(dx, dy)
        if radius <= TARGET_M:
            self.start_s = time_s
            self.center = tuple(pelvis)
            self.radius = radius
            self.angle = math.atan2(dy, dx)

    def pose(self, time_s):
        if self.start_s is None:
            distance = max(0., self.start_m - self.speed * time_s)
            center, angle = self.origin, self.direction
        else:
            progress = min(1., (time_s - self.start_s) / self.duration)
            center, distance = self.center, self.radius
            angle = self.angle + self.sweep * progress
        x = center[0] + distance * math.cos(angle)
        y = center[1] + distance * math.sin(angle)
        return x, y, angle + math.pi
