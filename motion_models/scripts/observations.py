"""Build causal observation histories and apply the current skill's field mask."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch


# Frame layout: 29 joint angles, 29 joint velocities, pelvis roll/pitch, then environment.
ROBOT_DIM = 60
ENV_FIELDS = {
    "visitor_bearing": ("cos_bearing", "sin_bearing"),
    "visitor_distance": ("distance_m",),
    "visitor_facing": ("cos_relative_heading", "sin_relative_heading"),
    "visitor_velocity": ("forward_m_s", "left_m_s"),
}


def input_layout(joint_names, config):
    frame = [f"position_rad/{name}" for name in joint_names]
    frame.extend(f"velocity_rad_s/{name}" for name in joint_names)
    frame.extend(["pelvis_roll_rad", "pelvis_pitch_rad"])
    for field, columns in ENV_FIELDS.items():
        frame.extend(f"{field}/{column}" for column in columns)
    offsets = range(1 - config["history_frames"], 1)
    return {"frame_columns": frame, "history_offsets": [i * config["history_stride"] for i in offsets],
            "command_columns": list(config["skills"])}


def validate_masks(config):
    masks = config["observation_masks"]
    if set(masks) != set(config["skills"]):
        raise ValueError("Each trained skill needs an observation mask")
    for skill, fields in masks.items():
        if not isinstance(fields, list) or set(fields) - ENV_FIELDS.keys():
            raise ValueError(f"Invalid observation mask for {skill}: {fields}")


def observation_frames(data, visible):
    """Create one fixed-width frame. Only access the selected environment fields."""
    joints = data["measured_joint_pos_rad"]
    velocities = data["measured_joint_vel_rad_s"]
    quat = data["measured_root_quat_wxyz"]
    rpy = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_euler("xyz")
    yaw = rpy[:, 2]
    environment = {}
    if visible.intersection({"visitor_bearing", "visitor_distance"}):
        visitor = data["visitor_position_xy_m"]
        if visitor.shape != (len(joints), 1, 2):
            raise ValueError("Expected one visitor XY position per frame")
        offset = visitor[:, 0] - data["measured_root_position_m"][:, :2]
        distance = np.linalg.norm(offset, axis=1)
        if "visitor_bearing" in visible:
            if np.any(distance < 1e-6):
                raise ValueError("Visitor bearing is undefined at the G1 origin")
            bearing = np.arctan2(offset[:, 1], offset[:, 0]) - yaw
            environment["visitor_bearing"] = np.column_stack((np.cos(bearing), np.sin(bearing)))
        environment["visitor_distance"] = distance[:, None]
    if "visitor_facing" in visible:
        heading = data["visitor_yaw_rad"][:, 0] - yaw
        environment["visitor_facing"] = np.column_stack((np.cos(heading), np.sin(heading)))
    if "visitor_velocity" in visible:
        vx, vy = data["visitor_velocity_xy_m_s"][:, 0].T
        c, s = np.cos(yaw), np.sin(yaw)
        environment["visitor_velocity"] = np.column_stack((c * vx + s * vy, -s * vx + c * vy))

    parts = [joints, velocities, rpy[:, :2]]
    for name, columns in ENV_FIELDS.items():
        if name in visible:
            parts.append(environment[name])
        else:
            parts.append(np.zeros((len(joints), len(columns)), dtype=np.float32))
    features = np.column_stack(parts).astype(np.float32)
    anchor = np.column_stack((joints, rpy)).astype(np.float32)
    if not np.isfinite(features).all() or not np.isfinite(anchor).all():
        raise ValueError("Nonfinite observed state or enabled environment field")
    return features, anchor


def model_inputs(features, frames, skill_codes, config):
    """Gather current and past frames. At episode start repeat the first observation."""
    offsets = np.arange(1 - config["history_frames"], 1) * config["history_stride"]
    history = features[np.maximum(frames[:, None] + offsets, 0)].reshape(len(frames), -1)
    command = np.eye(len(config["skills"]), dtype=np.float32)[skill_codes]
    return np.column_stack((history, command))


def active_columns(inputs, config):
    """The current command selects the same mask for every frame of its history."""
    skills = config["skills"]
    rows = []
    for skill in skills:
        frame = [True] * ROBOT_DIM
        for name, columns in ENV_FIELDS.items():
            frame.extend([name in config["observation_masks"][skill]] * len(columns))
        rows.append(frame * config["history_frames"] + [True] * len(skills))
    masks = torch.tensor(rows, dtype=torch.bool, device=inputs.device)
    commands = inputs[:, -len(skills):].argmax(dim=1)
    return masks[commands]


def fit_input_stats(inputs, config):
    active = active_columns(inputs, config)
    count = active.sum(dim=0).clamp_min(1)
    mean = inputs.masked_fill(~active, 0).sum(dim=0) / count
    centered = (inputs - mean).masked_fill(~active, 0)
    scale = (centered.square().sum(dim=0) / count).sqrt().clamp_min(0.01)
    # Keep the current skill as a categorical one-hot input.
    mean[-len(config["skills"]):] = 0
    scale[-len(config["skills"]):] = 1
    return mean, scale


def normalize_inputs(inputs, mean, scale, config):
    normalized = (inputs - mean) / scale
    return normalized.masked_fill(~active_columns(inputs, config), 0)


def wrap_angle(radians):
    return np.arctan2(np.sin(radians), np.cos(radians))
