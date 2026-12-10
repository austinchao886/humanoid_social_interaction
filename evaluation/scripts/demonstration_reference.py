"""Stream a named 50 Hz G1 demonstration in a scripted, checkpoint-free trial."""

import numpy as np
from scipy.spatial.transform import Rotation

from motion_models.scripts.masked_inference import Reference
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ


class DemonstrationReference:
    yaw_trace = None
    warmup_ticks = 150

    def __init__(self, path, names, skill, duration):
        with np.load(path, allow_pickle=False) as data:
            times = data["time_s"]
            joints = data["reference_joint_pos_rad"]
            rates = data["reference_joint_vel_rad_s"]
            quats = data["reference_root_quat_wxyz"]
            if data["joint_names"].tolist() != list(names) or str(data["skill_id"]) != skill:
                raise ValueError("Demonstration skill or joint layout differs from the scenario")
            count = round(duration * CONTROL_HZ)
            if (count < 2 or times.shape != (count,) or not np.allclose(times, np.arange(count) / CONTROL_HZ)
                    or joints.shape != (count, len(names)) or quats.shape != (count, 4)
                    or rates.shape != joints.shape or not np.isfinite(rates).all()
                    or not np.isfinite(joints).all() or not np.allclose(np.linalg.norm(quats, axis=1), 1, atol=1e-5)):
                raise ValueError("Expected a complete finite 50 Hz joint and unit-quaternion demonstration")
            angles = Rotation.from_quat(np.roll(quats, -1, axis=1)).as_euler("xyz")
            self.poses = np.column_stack((joints, np.unwrap(angles, axis=0)))
        self.rates = rates
        self.active_skill = skill
        self.tick = 0

    def warmup(self, tick, root, joints):
        if tick == 0:
            start = np.r_[joints, Rotation.from_quat(np.roll(root[3:7], -1)).as_euler("xyz")]
            u = np.clip(np.arange(self.warmup_ticks) / 100, 0, 1)[:, None]
            delta = self.poses[0] - start
            delta[31] = np.arctan2(np.sin(delta[31]), np.cos(delta[31]))
            self.initial = start + u**2 * (3 - 2 * u) * delta
            self.initial_rates = np.gradient(self.initial[:, :29], axis=0) * CONTROL_HZ
        return self._reference(tick, self.initial, self.initial_rates, 0)

    @staticmethod
    def _reference(tick, poses, rates, offset):
        first = max(tick - 2, 0)
        if tick % 10:
            return Reference(poses[tick], rates[tick], offset + first, None, None)
        frames = np.arange(first, tick + 61)
        rows = np.minimum(frames, len(poses) - 1)
        window_rates = rates[rows].copy()
        window_rates[frames >= len(poses)] = 0
        return Reference(poses[tick], rates[tick], offset + first, poses[rows], window_rates)

    def step(self, *, skill, **state):
        if skill != self.active_skill:
            raise ValueError("A single demonstration must retain its recorded skill")
        ref = self._reference(self.tick, self.poses, self.rates, self.warmup_ticks)
        self.tick += 1
        return ref
