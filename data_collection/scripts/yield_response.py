"""Reactive open-floor retreat and path clearing using measured planar state."""

import math

import numpy as np


class YieldResponse:
    def __init__(self, settings, hz):
        self.settings = settings
        self.dt = 1.0 / hz
        self.origin = None
        self.normal = None
        self.course = None
        self.risk_s = 0.0
        self.still_s = 0.0
        self.phase = "track"
        self.retreating = False
        self.retreat_origin = None
        self.retreat_normal = None

    def command(self, robot, visitor, velocity, robot_velocity, torso_yaw, normal_command):
        facing = normal_command[2]
        cfg = self.settings
        delta = visitor - robot
        distance = np.linalg.norm(delta)
        sight = delta / max(distance, 1e-8)
        person_speed = np.linalg.norm(velocity)
        if self.origin is None:
            if person_speed > 0.035:
                course = velocity / person_speed
                edge = np.array([-course[1], course[0]])
                lateral = np.dot(robot - visitor, edge)
                ahead = np.dot(robot - visitor, course)
                retreat = np.clip(np.dot(robot_velocity, course), cfg["assumed_retreat_m_s"], 0.24)
                predicted = distance - cfg["prediction_s"] * max(
                    0.0, -np.dot(velocity, sight) - retreat
                )
                risk = (
                    ahead > 0
                    and abs(lateral) < cfg["path_half_width_m"]
                    and predicted < cfg["yield_gap_m"]
                    and np.dot(velocity, sight) < -0.025
                )
                self.risk_s = self.risk_s + self.dt if risk else 0.0
                # Allow a slow approach one gait cycle to recover from a transient dip.
                dwell = (
                    cfg["slow_risk_dwell_s"]
                    if person_speed < cfg["slow_approach_m_s"]
                    else cfg["risk_dwell_s"]
                )
                if self.risk_s >= dwell:
                    self.origin = visitor.copy()
                    self.course = course.copy()
                    # Choose the nearer edge. For a centered encounter use the robot's left.
                    self.normal = edge if lateral > 0.025 else -edge
            else:
                self.risk_s = 0.0
        if self.origin is None:
            radial_speed = np.dot(velocity, sight)
            approaching = radial_speed < -0.025
            still = person_speed < 0.035
            gap_rate = np.dot(velocity - robot_velocity, sight)
            target = cfg["target_m"]
            # Brake before the measured pelvis finishes its backward swing.
            stopping_gap = distance + cfg["brake_lead_s"] * max(0.0, gap_rate)
            if radial_speed > 0.025 or stopping_gap > target + 0.025:
                self.retreating = False
            elif (approaching and distance < target) or (still and distance < target - 0.055):
                self.retreating = True
            if radial_speed > 0.025:
                self.retreat_origin = None
            if self.retreating:
                if self.retreat_origin is None:
                    self.retreat_origin = robot.copy()
                    self.retreat_normal = np.array([-sight[1], sight[0]])
                self.phase = "retreat"
                gait = cfg["reverse_gait_m_s"]
                # Use the original line of retreat to prevent cumulative sideways drift.
                normal = self.retreat_normal
                cross_error = np.dot(robot - self.retreat_origin, normal)
                cross_speed = np.dot(robot_velocity, normal)
                correction = np.clip(2.8 * cross_error + 0.65 * cross_speed, -0.33, 0.33)
                back = np.array([-normal[1], normal[0]])
                request = gait * back - correction * normal
                return 1, [*(request / np.linalg.norm(request)), 0.0], facing, gait
            self.phase = "track"
            if (approaching and distance < target + 0.22) or (
                still and abs(distance - target) <= 0.085
            ):
                return 0, [0.0, 0.0, 0.0], facing, 0.0
            return normal_command

        # Account for changing line of sight during the sideways step and pass.
        relative_v = velocity - robot_velocity
        yaw_rate = (delta[0] * relative_v[1] - delta[1] * relative_v[0]) / max(distance**2, 0.01)
        bearing = math.atan2(delta[1], delta[0])
        error = math.atan2(math.sin(bearing - torso_yaw), math.cos(bearing - torso_yaw))
        heading = bearing + np.clip(0.95 * error + 0.50 * yaw_rate, -0.48, 0.48)
        facing = [math.cos(heading), math.sin(heading), 0.0]
        self.still_s = self.still_s + self.dt if person_speed < 0.02 else 0.0
        if self.still_s >= cfg["rearm_stop_s"]:
            self.origin = None
            self.normal = None
            self.course = None
            self.still_s = self.risk_s = 0.0
            self.retreat_origin = None
            self.retreating = False
            self.phase = "track"
            return normal_command

        lateral = np.dot(robot - self.origin, self.normal)
        remaining = cfg["lateral_target_m"] - lateral
        if remaining > 0.055:
            self.phase = "sidestep"
            sideways = np.clip(1.35 * remaining, 0.22, cfg["sidestep_speed_m_s"])
            buffering = np.clip(
                (cfg["target_m"] + 0.05 - distance) * 0.9 + person_speed * 0.65, 0.0, 0.27
            )
            request = sideways * self.normal + buffering * self.course
            gait = np.linalg.norm(request)
            return 1, [*(request / gait), 0.0], facing, float(gait)
        self.phase = "clear"
        # Continue facing the passing visitor without following back into the lane.
        return 0, [0.0, 0.0, 0.0], facing, 0.0


class CorridorFootprint:
    """Conservative collision-geometry margin to the visitor's straight swept lane."""

    def __init__(self, model, origin, velocity, visitor_geom):
        self.origin = origin
        course = velocity / np.linalg.norm(velocity)
        self.normal = np.array([-course[1], course[0]])
        pelvis = model.body("pelvis").id
        descendants = {pelvis}
        for b, parent in enumerate(model.body_parentid):
            if parent in descendants:
                descendants.add(b)
        self.geoms = np.array(
            [
                i
                for i, b in enumerate(model.geom_bodyid)
                if b in descendants and (model.geom_contype[i] or model.geom_conaffinity[i])
            ]
        )
        if not self.geoms.size:
            raise ValueError("No G1 collision geometry")
        self.radii = model.geom_rbound[self.geoms]
        self.visitor_radius = model.geom_size[visitor_geom, 0]

    def margin(self, data):
        perpendicular = (data.geom_xpos[self.geoms, :2] - self.origin) @ self.normal
        return float(np.min(abs(perpendicular) - self.radii) - self.visitor_radius)
