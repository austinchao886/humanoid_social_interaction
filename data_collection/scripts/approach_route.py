"""Resolve approach routes and turn toward the visitor before translating."""

import argparse
import math
from pathlib import Path

import yaml


def unit(angle):
    return math.cos(angle), math.sin(angle)


def ramp_travel(t, duration, ramp):
    """Integral of a unit-speed trapezoid, clamped outside its motion interval."""
    t = min(duration,max(0., t))
    if t < ramp:
        return t*t/(2*ramp)
    if t < duration-ramp:
        return t-ramp/2
    return duration-ramp-(duration-t)**2/(2*ramp)


class RouteGeometry:
    def __init__(self, robot_xy, initial_yaw, cfg):
        import numpy as np

        self.cfg = cfg
        bearing = initial_yaw + math.radians(cfg["bearing_deg"])
        self.origin = robot_xy + cfg["initial_distance_m"] * np.array(unit(bearing))
        course = bearing + math.pi + math.radians(cfg.get("course_offset_deg", 0))
        self.velocity = cfg["speed_m_s"] * np.array(unit(course))
        self.kind = cfg.get("pilot_motion")
        self.yaw = (
            course if cfg["speed_m_s"] else initial_yaw + math.radians(cfg["visitor_yaw_deg"])
        )

    def pose(self, t):
        elapsed = max(0, min(t, self.cfg["walk_end_s"]) - self.cfg["walk_start_s"])
        if "yield_response" in self.cfg:
            duration = self.cfg["walk_end_s"] - self.cfg["walk_start_s"]
            span = self.cfg["speed_m_s"] * ramp_travel(elapsed, duration, 0.7)
            acceleration_start = 2.0
            if self.cfg["pass_speed_m_s"]:
                extra = ramp_travel(elapsed - acceleration_start, duration - acceleration_start, 0.8)
                span += (self.cfg["pass_speed_m_s"] - self.cfg["speed_m_s"]) * extra
            return self.origin + self.velocity / self.cfg["speed_m_s"] * span, self.yaw
        if self.cfg.get("motion_ramp_s") and self.kind != "hold":
            duration = self.cfg["walk_end_s"] - self.cfg["walk_start_s"]
            if self.kind == "reverse":
                pause = self.cfg["reverse_pause_s"]
                leg = (duration - pause)/2
                outward = ramp_travel(elapsed, leg, self.cfg["motion_ramp_s"])
                inward = ramp_travel(elapsed-leg-pause, leg, self.cfg["motion_ramp_s"])
                yaw = self.yaw + math.pi * (1. - min(1., max(0., (elapsed-leg)/pause)))
                return self.origin + self.velocity*(inward-outward), yaw
            sign = -1. if self.kind == "away" else 1.
            span = ramp_travel(elapsed, duration, self.cfg["motion_ramp_s"])
            return self.origin + sign*self.velocity*span, self.yaw + (math.pi if sign<0 else 0.)
        if self.kind in ("away", "reverse"):
            # Reverse midway through the recorded motion interval, then stop.
            duration = self.cfg["walk_end_s"] - self.cfg["walk_start_s"]
            sign = -1. if self.kind == "away" or elapsed <= duration/2 else 1.
            span = elapsed if self.kind == "away" else min(elapsed, duration-elapsed)
            return self.origin - self.velocity * span, self.yaw + (math.pi if sign < 0 else 0.)
        return self.origin + self.velocity * elapsed, self.yaw


class TurnFirst:
    def __init__(self, cfg, hz):
        self.cfg = cfg
        self.required = math.ceil(cfg["turn_dwell_s"] * hz)
        self.aligned = 0
        self.released = False

    def command(self, state, xy, visitor_velocity, robot_velocity, normal):
        import numpy as np

        cfg = self.cfg
        offset = xy - state.root_pose[:2]
        distance = np.linalg.norm(offset)
        direction = offset / max(distance, 1e-9)
        bearing = math.atan2(direction[1], direction[0])
        yaw = state.torso_yaw
        error = math.atan2(math.sin(bearing - yaw), math.cos(bearing - yaw))
        if not self.released:
            self.aligned = (
                self.aligned + 1 if abs(math.degrees(error)) <= cfg["turn_release_deg"] else 0
            )
            self.released = self.aligned >= self.required
            if not self.released:
                heading = yaw + np.clip(1.25 * error, -cfg["turn_lead_rad"], cfg["turn_lead_rad"])
                return 1, [0.0, 0.0, 0.0], [*unit(heading), 0.0], 0.0

        visitor_radial = np.dot(visitor_velocity, direction)
        pilot_outgoing = cfg.get("motion_ramp_s") and visitor_radial > 0.01
        if visitor_radial >= -0.01 and not pilot_outgoing:
            return normal
        # The visitor keeps closing while SONIC brakes and changes step direction.
        error_m = distance - cfg["desired_distance_m"]
        relative_speed = np.dot(robot_velocity - visitor_velocity, direction)
        predicted = error_m - cfg["braking_horizon_s"] * relative_speed
        speed = visitor_radial + cfg["distance_gain_s_inv"] * (
            predicted + cfg["incoming_lead_s"] * visitor_radial
        )
        if abs(speed) < 0.055:
            return 0, [0.0, 0.0, 0.0], normal[2], 0.0
        limit = cfg["speed_limit_m_s"]
        if speed < 0:
            limit = cfg["max_retreat_gait_m_s"]
        gait = np.clip(abs(speed), cfg["minimum_walk_speed_m_s"], limit)
        return 1, [*(np.sign(speed) * direction), 0.0], normal[2], float(gait)


PILOT_MOTIONS = ("hold", "incoming", "away", "reverse")


def pilot_settings(config, group, motion):
    family = config["approach_pilot"][group]
    near = family["initial_distance_m"] <= 1.
    start = 3. if near else 6.
    return {**config["approach_visitor"], **config["approach_route_defaults"], **family,
            "motion_ramp_s": 0.9, "reverse_pause_s": 0.8, "incoming_lead_s": 0.32,
            "route_id": f"pilot_{group}_{motion}", "group_id": f"pilot-{group}",
            "pilot_motion": motion, "visitor_yaw_deg": 70., "walk_start_s": start,
            "walk_end_s": start + (7. if motion == "reverse" else 5.),
            "duration_s": start + (12. if motion == "reverse" else 10.),
            "speed_m_s": 0. if motion == "hold" else family["speed_m_s"]}


def yield_settings(config, route):
    """Keep the trial geometry separate from the teacher's shared response settings."""
    return {
        **config["approach_visitor"],
        **config["approach_route_defaults"],
        **config["yield_route_defaults"],
        **config["yield_routes"][route],
        "route_id": route,
        "group_id": "yield-" + route,
        "yield_response": config["approach_yield"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route")
    parser.add_argument("out", type=Path)
    parser.add_argument("--takeover-checkpoint", type=Path)
    parser.add_argument("--focus", choices=["brake", "third_step"])
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "config/config.yaml"
    config = yaml.safe_load(path.read_text())
    settings = config["approach_visitor"]
    if args.route in ("forward_stall", "midrange_stall", "terminal_stall"):
        if not args.takeover_checkpoint:
            parser.error("Forward stall capture requires a learner checkpoint")
        settings = pilot_settings(config, "h", "hold")
        settings.update(route_id=args.route, group_id="forward-stall-front", bearing_deg=0, initial_distance_m=2.0)
    elif args.route in config["yield_routes"]:
        settings = yield_settings(config, args.route)
    elif args.route.startswith("pilot_"):
        parts = args.route.split("_")
        if len(parts) != 3 or parts[1] not in config["approach_pilot"] or parts[2] not in PILOT_MOTIONS:
            parser.error("Expected pilot_GROUP_MOTION from the configured approach pilot")
        settings = pilot_settings(config, parts[1], parts[2])
    elif args.route != "turn_follow":
        if args.route not in config["approach_routes"]:
            parser.error(
                f"Unknown route {args.route}. Choose from {', '.join(config['approach_routes'])}."
            )
        settings = {
            **settings,
            **config["approach_route_defaults"],
            **config["approach_routes"][args.route],
            "route_id": args.route,
        }
    if args.takeover_checkpoint:
        import hashlib
        if args.route not in ("forward_stall", "midrange_stall", "terminal_stall") and args.route not in config["yield_routes"]:
            parser.error("Takeover needs a configured yielding route")
        checkpoint = args.takeover_checkpoint.resolve(strict=True).relative_to(Path.cwd())
        settings["takeover"] = {
            **config["approach_takeover"], "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
    if args.route in ("forward_stall", "midrange_stall", "terminal_stall"):
        settings["takeover"].update(config["forward_stall_capture"], focus="forward", target_m=settings["desired_distance_m"],
                                    label_until_s=settings["duration_s"] - .12)
        if args.route in ("midrange_stall", "terminal_stall"):
            settings["takeover"].update(config[args.route + "_capture"])
            settings.update(config["midrange_teacher"])
        settings["native_observation_checkpoint"] = str(checkpoint)
    if args.focus == "third_step":
        if args.route != "midrange_stall" or not args.takeover_checkpoint:
            parser.error("Third-step capture requires midrange_stall and a learner checkpoint")
        settings["takeover"]["minimum_sequence"] = 3
    elif args.focus:
        if args.route != "retreat_stop" or not args.takeover_checkpoint:
            parser.error("Braking capture requires retreat_stop and a learner checkpoint")
        settings["takeover"].update(config["approach_braking"], focus=args.focus,
                                    target_m=settings["yield_response"]["target_m"],
                                    label_until_s=settings["duration_s"] - .12)
    args.out.write_text(yaml.safe_dump({"approach_visitor": settings}, sort_keys=False))


if __name__ == "__main__":
    main()
