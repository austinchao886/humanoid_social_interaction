"""Manual inputs for one isolated simulation. The physics loop owns all MuJoCo writes."""
import json
import math
from pathlib import Path
import time


def write_json(path, value):
    # Each mailbox has one writer. Readers see one complete revision.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class StartupCancelled(Exception):
    pass


class ManualControls:
    def __init__(self, folder, settings):
        self.folder = Path(folder)
        self.x, self.y = settings["visitor"]["position_xy_m"]
        self.yaw = math.radians(settings["visitor"]["yaw_keyframes_deg"][0][1])
        self.pose_revision = 0
        self.schedule = []
        self.last_state = None
        self.command = {}

    def stopped(self):
        return (self.folder / "stop.request").exists()

    def check_startup(self):
        if self.stopped():
            raise StartupCancelled()

    def inputs(self, dt):
        path = self.folder / "control.json"
        stamp = path.stat().st_mtime_ns
        if stamp != self.last_state:
            self.command = json.loads(path.read_text())
            self.last_state = stamp
        command = self.command
        if command["pose_revision"] != self.pose_revision:
            self.x, self.y, degrees = command["pose"]
            self.yaw = math.radians(degrees)
            self.pose_revision = command["pose_revision"]
        if time.monotonic() <= command["keys_until"]:
            keys = command["keys"]
            dx = int("w" in keys) - int("s" in keys)
            dy = int("a" in keys) - int("d" in keys)
            scale = 0.4 * dt / max(1.0, math.hypot(dx, dy))
            self.x += dx * scale
            self.y += dy * scale
            self.yaw += math.radians(90) * dt * (int("q" in keys) - int("e" in keys))
        return command["skill"], (self.x, self.y), self.yaw

    def update(self, tick, seconds, physics, policy):
        executing = policy.active_skill
        if not self.schedule or self.schedule[-1]["skill"] != executing:
            self.schedule.append(dict(time_s=seconds, skill=executing))
        if tick % 5:
            return
        actor = physics.visitor.read_pose()
        state = dict(time_s=seconds, skill=executing, requested=self.command["skill"],
                     visitor=[actor.x_m, actor.y_m, math.degrees(actor.yaw_rad)],
                     robot=[*physics.data.qpos[:2], math.degrees(math.atan2(physics.torso.xmat[3], physics.torso.xmat[0]))],
                     qpos=physics.data.qpos.tolist(), last_wrist_m=physics.data.body("right_wrist_yaw_link").xpos.tolist())
        write_json(self.folder / "live.json", state)
