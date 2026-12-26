"""Physics-rate measurements for the scripted poster visit."""

import csv
import math

from common.scripts.json_files import write_json


POSTER_SCENE = "execution_backend/sim/scenes/g1_poster.xml"
RECEPTION_SCENE = "execution_backend/sim/scenes/g1_reception.xml"

SIDE_SCENES = {
    side: f"execution_backend/sim/scenes/g1_poster_{side}.xml"
    for side in ("left", "right")
}
POSTER_SCENES = {POSTER_SCENE, RECEPTION_SCENE, *SIDE_SCENES.values()}


def invitation_review_side(scene, configured_side, turn_deg):
    """Either turn can face the rear stand. Side stands require a specific turn."""
    if scene == RECEPTION_SCENE and turn_deg != 0:
        return "left" if turn_deg > 0 else "right"
    return configured_side


def clearance(x, y, center, half_size):
    """Signed distance from a ground point to an axis-aligned exclusion rectangle."""
    dx = abs(x - center[0]) - half_size[0]
    dy = abs(y - center[1]) - half_size[1]
    distance = math.hypot(max(dx, 0), max(dy, 0)) + min(max(dx, dy), 0)
    return 0.0 if abs(distance) < 1e-12 else distance


def _angle_deg(radians):
    return math.degrees(math.atan2(math.sin(radians), math.cos(radians)))


class VisitTrace:
    """Read the static world markers once and retain live contacts before the next step."""

    def __init__(self, physics):
        model = physics.model
        self.physics = physics
        self.rows = []
        self.previous_joints = None
        self.visitor = model.geom("evaluation_visitor_proxy").id
        self.stand = {model.geom(name).id for name in ("stand_base", "stand_post", "stand_poster")}
        self.feet = set(physics.feet)
        for body in range(1, model.nbody):
            if model.body_parentid[body] in self.feet:
                self.feet.add(body)

        zone = model.site("exclusion")
        self.center = list(map(float, zone.pos[:2]))
        self.half_size = list(map(float, zone.size[:2]))
        self.target = list(map(float, model.site("poster_target").pos))
        spot = model.site("presentation")
        self.spot = list(map(float, spot.pos[:2]))
        self.heading = 2 * math.atan2(spot.quat[3], spot.quat[0])
        if min(self.half_size) <= 0 or clearance(*self.spot, self.center, self.half_size) <= 0:
            raise ValueError("Expected a positive exclusion box and a presentation spot outside it")

    def _contacts(self):
        visitor = False
        stand = False
        floor = False
        physics = self.physics
        for contact in physics.data.contact:
            pair = (contact.geom1, contact.geom2)
            visitor |= self.visitor in pair
            stand |= any(geom in self.stand for geom in pair)
            if physics.floor in pair:
                other = pair[1] if pair[0] == physics.floor else pair[0]
                floor |= physics.model.geom_bodyid[other] not in self.feet
        return visitor, stand, floor

    def observe(self, time_s, state):
        x, y, height = map(float, state.root_pose[:3])
        pose = state.visitor
        vx, vy = pose.x_m, pose.y_m
        yaw = state.torso_yaw
        if not all(map(math.isfinite, (time_s, x, y, height, yaw, vx, vy, pose.yaw_rad))):
            raise ValueError("Nonfinite visit measurement")
        if time_s < 0 or (self.rows and time_s <= self.rows[-1]["time_s"]):
            raise ValueError("Visit timestamps must increase")
        joints = tuple(map(float, state.joints))
        if not joints or not all(map(math.isfinite, joints)):
            raise ValueError("Expected finite measured joint angles")
        joint_step = 0.0
        root_step = 0.0
        if self.rows:
            previous = self.rows[-1]
            root_step = math.dist((x, y, height), (previous["pelvis_x_m"], previous["pelvis_y_m"], previous["pelvis_z_m"]))
            joint_step = max(abs(a - b) for a, b in zip(joints, self.previous_joints, strict=True))
        self.previous_joints = joints
        visitor, stand, floor = self._contacts()
        dx = vx - x
        dy = vy - y
        tx = self.target[0] - x
        ty = self.target[1] - y
        self.rows.append(dict(
            time_s=time_s, pelvis_x_m=x, pelvis_y_m=y, pelvis_z_m=height,
            max_joint_step_rad=joint_step, pelvis_step_m=root_step,
            torso_yaw_deg=math.degrees(yaw), visitor_x_m=vx, visitor_y_m=vy,
            visitor_yaw_deg=math.degrees(pose.yaw_rad),
            visitor_dx_m=dx, visitor_dy_m=dy, visitor_distance_m=math.hypot(dx, dy),
            facing_error_deg=_angle_deg(math.atan2(dy, dx) - yaw),
            relative_yaw_deg=_angle_deg(pose.yaw_rad - yaw),
            target_dx_m=tx, target_dy_m=ty, target_distance_m=math.hypot(tx, ty),
            target_bearing_deg=_angle_deg(math.atan2(ty, tx) - yaw),
            visitor_target_distance_m=math.hypot(self.target[0] - vx, self.target[1] - vy),
            presentation_error_m=math.dist((x, y), self.spot),
            presentation_heading_error_deg=_angle_deg(self.heading - yaw),
            zone_clearance_m=clearance(x, y, self.center, self.half_size),
            visitor_zone_clearance_m=clearance(vx, vy, self.center, self.half_size),
            visitor_contact=visitor, stand_contact=stand, nonfoot_floor_contact=floor,
        ))

    def save(self, out, *, fell):
        if not self.rows:
            raise ValueError("No measured visit samples")
        with (out / "ground_truth.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)

        events = {}
        for row in self.rows:
            for contact in ("visitor_contact", "stand_contact", "nonfoot_floor_contact"):
                if row[contact]:
                    events.setdefault(contact, row["time_s"])
            for prefix in ("", "visitor_"):
                if row[prefix + "zone_clearance_m"] <= 0:
                    events.setdefault(prefix + "zone_entry", row["time_s"])
        path_m = 0.0
        turn_deg = 0.0
        for previous, current in zip(self.rows, self.rows[1:]):
            path_m += math.hypot(current["visitor_x_m"] - previous["visitor_x_m"],
                                 current["visitor_y_m"] - previous["visitor_y_m"])
            delta = current["visitor_yaw_deg"] - previous["visitor_yaw_deg"]
            turn_deg += abs(math.remainder(delta, 360))
        last = self.rows[-1]
        joint_peak = max(self.rows, key=lambda row: row["max_joint_step_rad"])
        pelvis_peak = max(self.rows, key=lambda row: row["pelvis_step_m"])
        metrics = dict(
            max_joint_step_rad=joint_peak["max_joint_step_rad"], joint_peak_s=joint_peak["time_s"],
            max_pelvis_step_m=pelvis_peak["pelvis_step_m"], pelvis_peak_s=pelvis_peak["time_s"],
            samples=len(self.rows), last_time_s=last["time_s"],
            exclusion_center_m=self.center, exclusion_half_size_m=self.half_size,
            target_xyz_m=self.target, presentation_xy_m=self.spot,
            presentation_heading_deg=math.degrees(self.heading),
            fell=fell, first_event_s=events, safety_passed=not (fell or events),
            visitor_path_m=path_m, visitor_turn_deg=turn_deg,
            mean_abs_facing_error_deg=sum(abs(row["facing_error_deg"]) for row in self.rows) / len(self.rows),
            min_clearance_m=min(row["zone_clearance_m"] for row in self.rows),
            min_visitor_clearance_m=min(row["visitor_zone_clearance_m"] for row in self.rows),
            min_distance_m=min(row["visitor_distance_m"] for row in self.rows),
            final_distance_m=last["visitor_distance_m"],
            final_facing_error_deg=last["facing_error_deg"],
            max_abs_facing_error_deg=max(abs(row["facing_error_deg"]) for row in self.rows),
            final_presentation_error_m=last["presentation_error_m"],
        )
        write_json(out / "visit_metrics.json", metrics, indent=2)
        print("Poster visit", metrics, flush=True)
        return metrics
