"""Publish timed G1 joint references to SONIC's native protocol-v1 pose input."""

from contextlib import contextmanager
from pathlib import Path
import time

import numpy as np
import zmq
from gear_sonic.envs.env_utils.joint_utils import G1_ISAACLab_ORDER
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message

from execution_backend.scripts.config import read_yaml_config

CONFIG = Path(__file__).resolve().parents[1] / "config/config.yaml"
POSE_TOPIC = b"pose"
CONTROL_HZ = 50


@contextmanager
def open_reference_stream(config_path=CONFIG, *, timeout_s=8):
    """Bind the configured publisher and wait for a compatible subscription."""
    settings = read_yaml_config(config_path)["reference_stream"]
    if settings["host"] != "127.0.0.1":
        raise ValueError("The simulation publisher expects the loopback endpoint")
    endpoint = f"tcp://{settings['host']}:{settings['port']}"
    socket = zmq.Context.instance().socket(zmq.XPUB)
    try:
        socket.bind(endpoint)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
            if socket.poll(remaining_ms, zmq.POLLIN):
                subscription = socket.recv()
                if subscription[:1] == b"\x01" and POSE_TOPIC.startswith(subscription[1:]):
                    yield socket
                    return
        raise TimeoutError(f"No pose subscriber at {endpoint}. Start the SONIC controller.")
    finally:
        socket.close(linger=500)


def send_reference(socket, *, joint_names, joint_pos_rad, joint_vel_rad_s,
                   root_quat_wxyz, first_frame):
    """Send one frame or a consecutive 50 Hz window. first_frame is its global index.

    Positions and velocities use joint_names order. Orientations are world-frame
    pelvis quaternions in wxyz order. Windows from one publisher may overlap.
    """
    names = tuple(joint_names)
    if len(names) != 29 or set(names) != set(G1_ISAACLab_ORDER):
        raise ValueError("Expected exactly the 29 named G1 body joints")
    positions = np.atleast_2d(np.asarray(joint_pos_rad, dtype=np.float32))
    velocities = np.atleast_2d(np.asarray(joint_vel_rad_s, dtype=np.float32))
    rotations = np.atleast_2d(np.asarray(root_quat_wxyz, dtype=np.float32))
    count = len(positions)
    if count == 0 or positions.shape != (count, 29) or velocities.shape != positions.shape:
        raise ValueError("Joint positions and velocities must both have shape [N, 29]")
    if rotations.shape != (count, 4):
        raise ValueError("Expected one pelvis quaternion per frame")
    if not all(np.isfinite(array).all() for array in (positions, velocities, rotations)):
        raise ValueError("Motion reference contains a nonfinite value")
    norms = np.linalg.norm(rotations, axis=1)
    if np.any(abs(norms - 1) > 0.02):
        raise ValueError("Expected unit pelvis quaternions")
    if not isinstance(first_frame, (int, np.integer)) or not 0 <= first_frame <= 2**31 - count:
        raise ValueError("Invalid starting frame for the native stream")

    order = [names.index(name) for name in G1_ISAACLab_ORDER]
    fields = {
        "joint_pos": positions[:, order],
        "joint_vel": velocities[:, order],
        "body_quat_w": rotations / norms[:, None],
        "frame_index": np.arange(first_frame, first_frame + count, dtype=np.int64),
    }
    socket.send(pack_pose_message(fields, topic=POSE_TOPIC.decode(), version=1))
