"""Native Teacher turn commands for an already-near, stationary visitor."""

import math


class HandoverFrame:
    def __init__(self, pelvis_yaw):
        self.cosine = math.cos(pelvis_yaw)
        self.sine = math.sin(pelvis_yaw)

    def direction(self, vector):
        x, y, z = vector
        return [self.cosine * x + self.sine * y, -self.sine * x + self.cosine * y, z]

    def command(self, mode, move, face, speed):
        return mode, self.direction(move), self.direction(face), speed

    def near_turn(self, tick, hz, torso_yaw, offset):
        """Take a short settling step, then hold position and face the visitor."""
        x, y = offset
        bearing = math.atan2(y, x)
        error = math.atan2(math.sin(bearing - torso_yaw), math.cos(bearing - torso_yaw))
        heading = bearing + max(-0.24, min(0.24, 0.32 * error))
        face = [math.cos(heading), math.sin(heading), 0.0]
        distance = math.hypot(x, y)
        if distance > 0 and tick < round(0.4 * hz):
            return self.command(1, [x / distance, y / distance, 0.0], face, 0.22)
        return self.command(0, [0.0, 0.0, 0.0], face, 0.0)
