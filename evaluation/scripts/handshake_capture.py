"""Record aligned state/action pairs and the exact windows delivered to the SONIC publisher."""

from collections import defaultdict

import numpy as np

from evaluation.scripts.scenarios import GESTURES
from motion_models.scripts.masked_flow import pelvis_angles
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ


class HandshakeCapture:
    def __init__(self):
        self.rows = defaultdict(list)
        self.windows = defaultdict(list)
        self.wave_inputs = []
        self.wave_ticks = []

    def command(self, tick, skill, observation, frame, state, window, wave_observation=None):
        if wave_observation is not None:
            self.wave_ticks.append(tick)
            self.wave_inputs.append(wave_observation)
        if window is not None:
            self.window = window
            self.windows["publish_tick"].append(tick)
            self.windows["first_frame"].append(window["first_frame"])
            self.windows["length"].append(len(window["joint_pos_rad"]))
            for key in ("joint_pos_rad", "joint_vel_rad_s", "root_quat_wxyz"):
                self.windows[key].append(np.array(window[key], dtype=np.float32))
        index = frame - self.window["first_frame"]
        if not 0 <= index < len(self.window["joint_pos_rad"]):
            raise ValueError("No published target for this control tick")
        joints = self.window["joint_pos_rad"][index]
        quat = self.window["root_quat_wxyz"][index]
        data = dict(time_s=tick / CONTROL_HZ, physics_time_s=state.physics_time_s, reference_frame=frame,
                    skill=skill, wave_model_active=skill in GESTURES,
                    target32=np.r_[joints, pelvis_angles(quat)], target_root_quat_wxyz=quat,
                    target_joint_vel_rad_s=self.window["joint_vel_rad_s"][index],
                    measured32=np.r_[state.joints, pelvis_angles(state.root_pose[3:7])],
                    measured_joint_vel_rad_s=state.joint_velocities, root_pose=state.root_pose,
                    root_velocity=state.root_velocity, visitor_xy_yaw=[state.visitor.x_m, state.visitor.y_m,
                                                                      state.visitor.yaw_rad])
        if observation is not None:
            data["observation86"] = observation
        for key, value in data.items():
            self.rows[key].append(value)

    def response(self, state, visitor_contact):
        self.rows["response_physics_time_s"].append(state.physics_time_s)
        self.rows["response32"].append(np.r_[state.joints, pelvis_angles(state.root_pose[3:7])])
        self.rows["visitor_contact"].append(visitor_contact)

    def save(self, out, names):
        arrays = {k: np.asarray(v) for k, v in self.rows.items()}
        n = len(arrays["skill"])
        dt = 1 / CONTROL_HZ
        if (("observation86" in arrays and arrays["observation86"].shape != (n, 86)) or
                any(arrays[k].shape != (n, 32) for k in ("target32", "measured32", "response32")) or
                any(not np.isfinite(v).all() for v in arrays.values() if v.dtype.kind == "f") or
                not np.allclose(np.diff(arrays["physics_time_s"]), dt, atol=1e-7, rtol=0) or
                not np.allclose(arrays["response_physics_time_s"] - arrays["physics_time_s"], dt, atol=1e-7, rtol=0) or
                not np.allclose(arrays["response32"][:-1], arrays["measured32"][1:], atol=1e-7, rtol=0)):
            raise ValueError("Gesture sequence capture lost observation, reference or response alignment")
        np.savez_compressed(out / "synchronized.npz", **arrays, joint_names=names,
                            wave_input_ticks=self.wave_ticks, wave_input86=self.wave_inputs)
        packets = {k: np.concatenate(v) if k in ("joint_pos_rad", "joint_vel_rad_s", "root_quat_wxyz")
                   else np.asarray(v) for k, v in self.windows.items()}
        np.savez_compressed(out / "published_windows.npz", **packets, joint_names=names)
