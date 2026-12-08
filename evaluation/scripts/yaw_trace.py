"""Record model yaw and the outgoing heading windows on the nominal reference clock."""

import msgpack
import numpy as np
from scipy.spatial import cKDTree
import zmq


class YawTrace:
    def __init__(self, *, record_poses=False):
        self.socket = zmq.Context.instance().socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
        self.socket.connect("tcp://127.0.0.1:5557")
        self.record_poses = record_poses
        self.raw_pose = []
        self.sent_joints = []
        self.native = []
        self.predictions = []
        self.publications = []

    def close(self):
        self.socket.close(0)

    def prediction(self, tick, anchor, knots, interpolated):
        self.predictions.append((tick, float(anchor), knots.copy(), interpolated[:, 31].copy()))
        if self.record_poses:
            self.raw_pose.append(interpolated.copy())

    def publication(self, tick, warmup, window):
        if window is not None:
            # Match the protocol-v1 transport precision, normalization and frame numbering.
            q = np.asarray(window["root_quat_wxyz"], dtype=np.float32)
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            if self.record_poses:
                self.sent_joints.append(np.asarray(window["joint_pos_rad"], dtype=np.float32).copy())
            self.publications.append((tick, window["first_frame"] - warmup, q.copy()))
        self.drain()

    def drain(self):
        while self.socket.poll(0):
            message = msgpack.unpackb(self.socket.recv()[len(b"g1_debug") :], raw=False)
            self.native.append(
                (message["index"], message["body_q_measured"], message["base_quat_target"])
            )

    def save(self, out, trace, joint_positions):
        self.drain()
        if self.record_poses:
            np.savez_compressed(out / "lateral_plans.npz", raw_pose=self.raw_pose,
                                sent_joints=np.concatenate(self.sent_joints))
        decision, anchor, knots, dense = map(np.asarray, zip(*self.predictions))
        packet, first, chunks = zip(*self.publications)
        index, measured, native_q = map(np.asarray, zip(*self.native))
        error, rows = cKDTree(trace["qpos"][:, joint_positions]).query(measured, k=2)
        use = (error[:, 0] < 2e-6) & (error[:, 1] > 2e-6)
        matched = rows[use, 0]
        if len(matched) < 2 or np.any(np.diff(matched) <= 0):
            raise ValueError("Native telemetry could not be aligned to the physics clock")
        np.savez_compressed(
            out / "yaw_trace.npz",
            decision_tick=decision,
            anchor_yaw=anchor,
            world_yaw_knots=knots,
            raw_yaw=dense,
            publish_tick=packet,
            first_tick=first,
            length=[len(c) for c in chunks],
            published_quat=np.concatenate(chunks),
            native_index=index[use],
            native_time_s=trace["time_s"][matched],
            native_target_quat=native_q[use],
            native_match_rad=error[use, 0],
        )
