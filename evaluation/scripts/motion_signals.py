"""Record policy targets and align SONIC debug packets to the actual MuJoCo state."""

import msgpack
import numpy as np
from scipy.spatial import cKDTree
import zmq


class MotionSignals:
    def __init__(self):
        self.socket = zmq.Context.instance().socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
        self.socket.connect("tcp://127.0.0.1:5557")
        self.native = []
        self.expected = []
        self.revision = []
        self.revision_ticks = []
        self.previous = None

    def close(self):
        self.socket.close(0)

    def drain(self):
        while self.socket.poll(0):
            msg = self.socket.recv()[len(b"g1_debug") :]
            p = msgpack.unpackb(msg, raw=False)
            self.native.append((p["index"], p["body_q_target"], p["body_q_measured"]))

    def tick(self, index, reference, window, warmup):
        self.drain()
        self.expected.append(np.array(reference, copy=True))
        if window is None:
            return
        # Compare the exact same future frame in two successive published windows.
        frame = warmup + index + 10
        if self.previous is not None:
            old_i = frame - self.previous["first_frame"]
            new_i = frame - window["first_frame"]
            old, new = self.previous["joint_pos_rad"], window["joint_pos_rad"]
            if 0 <= old_i < len(old) and 0 <= new_i < len(new):
                self.revision.append(new[new_i] - old[old_i])
                self.revision_ticks.append(index)
        self.previous = window

    def save(self, output, trace, positions, names):
        self.drain()
        if not self.native:
            raise ValueError("No SONIC telemetry for signal comparison")
        index, target, measured = map(np.asarray, zip(*self.native))
        q = np.asarray(trace["qpos"])[:, positions]
        error, rows = cKDTree(q).query(measured, k=2)
        use = (error[:, 0] < 2e-6) & (error[:, 1] > 2e-6)
        matched = rows[use, 0]
        if not len(matched) or np.any(np.diff(matched) <= 0):
            raise ValueError("Native measurements do not uniquely align in time")
        times = np.asarray(trace["time_s"])
        np.savez_compressed(
            output / "motion_signals.npz",
            names=names,
            tick_reference=self.expected,
            native_time_s=times[matched],
            native_reference=target[use],
            native_measured=measured[use],
            native_index=index[use],
            match_error_rad=error[use, 0],
            revision_ticks=self.revision_ticks,
            revision_rad=self.revision,
        )
