"""Build the checkpoint's live masked observation when a native teacher packet arrives."""

import numpy as np
import torch

from motion_models.scripts.masked_flow import (
    LABELS,
    conditioning_at,
    masked_frames,
    measured_xy_velocity,
    observation_masks,
    pelvis_angles,
)


class NativeObservationStream:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        spec = state["masked_policy"]
        self.mask = observation_masks(spec["masks"], spec["version"])["approach_visitor"]
        self.mean = state["mean_x"].numpy()
        self.timeline = [{"time_s": 0.0, "intent": LABELS["approach_visitor"]}]
        self.rows = []
        self.previous_xy = None
        self.previous_time = None

    def record(self, packet, sim):
        if not sim["time_s"]:
            return
        start = max(0, len(sim["time_s"]) - 80)
        distances = np.linalg.norm(
            np.asarray(sim["joints"][start:]) - packet["body_q_measured"], axis=1
        )
        hits = np.flatnonzero(distances < 2e-6)
        if len(hits) != 1:
            raise ValueError(
                f"Native packet {packet['index']} has {len(hits)} matching physics substeps"
            )
        i = start + int(hits[0])
        t = sim["time_s"][i]
        xy = np.asarray(sim["visitor_xy_yaw"][i][:2], dtype=np.float32)
        velocity = measured_xy_velocity(
            xy, self.previous_xy, None if self.previous_time is None else t - self.previous_time
        )
        root = np.asarray(sim["qpos"][i][:7], dtype=np.float32)
        obs = masked_frames(
            np.asarray(sim["joints"][i], dtype=np.float32),
            np.asarray(sim["joint_velocities"][i], dtype=np.float32),
            root,
            np.asarray(sim["root_velocity"][i], dtype=np.float32),
            xy,
            t,
            conditioning_at(t, self.timeline),
            self.mean,
            self.mask,
            visitor_velocity_xy=velocity,
        )
        pose = np.r_[
            packet["body_q_target"],
            pelvis_angles(np.asarray(packet["base_quat_target"], dtype=np.float32)),
        ]
        self.rows.append((packet["index"], i, t, obs, pose.astype(np.float32)))
        self.previous_xy, self.previous_time = xy, t

    def save(self, path):
        index, substep, time, obs, target = zip(*self.rows)
        np.savez_compressed(
            path,
            native_index=index,
            physics_substep=substep,
            physics_time_s=time,
            observation86=obs,
            target32=target,
        )
