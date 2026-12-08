"""Resolve approach routes and turn toward the visitor before translating."""

import argparse
import math
from pathlib import Path

import yaml


def unit(angle):
    return math.cos(angle), math.sin(angle)


class RouteGeometry:
    def __init__(self, robot_xy, initial_yaw, cfg):
        import numpy as np

        self.cfg = cfg
        bearing = initial_yaw + math.radians(cfg["bearing_deg"])
        self.origin = robot_xy + cfg["initial_distance_m"] * np.array(unit(bearing))
        course = bearing + math.pi + math.radians(cfg.get("course_offset_deg", 0))
        self.velocity = cfg["speed_m_s"] * np.array(unit(course))
        self.yaw = (
            course if cfg["speed_m_s"] else initial_yaw + math.radians(cfg["visitor_yaw_deg"])
        )

    def pose(self, t):
        elapsed = max(0, min(t, self.cfg["walk_end_s"]) - self.cfg["walk_start_s"])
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
        if visitor_radial >= -0.01:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "config/config.yaml"
    config = yaml.safe_load(path.read_text())
    settings = config["approach_visitor"]
    if args.route != "turn_follow":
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
    args.out.write_text(yaml.safe_dump({"approach_visitor": settings}, sort_keys=False))


if __name__ == "__main__":
    main()
