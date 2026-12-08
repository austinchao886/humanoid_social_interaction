"""Prepare model inputs for the random-distance approach fit."""

from pathlib import Path

import numpy as np
import yaml

from motion_models.scripts.masked_flow import (
    conditioning_at, episode_observations, pelvis_angles, schedule_for,
)
from common.scripts.config import read_yaml_config


def paired_targets(state, episode, meta):
    xy = episode["measured_root_position_m"]
    vp = episode["visitor_position_xy_m"][:, 0]
    t = episode["time_s"]
    obj = np.column_stack((xy, episode["measured_root_quat_wxyz"]))
    vel = np.column_stack(
        (
            episode["measured_root_lin_vel_m_s"],
            episode["measured_root_ang_vel_rad_s"],
        )
    )
    obs, _ = episode_observations(
        episode["measured_joint_pos_rad"],
        episode["measured_joint_vel_rad_s"],
        obj,
        vel,
        vp,
        t,
        conditioning_at(t, schedule_for(meta["skill_schedule"])),
        state["mean_x"].numpy(),
        state["masked_policy"]["masks"],
    )
    target = np.column_stack(
        (
            episode["reference_joint_pos_rad"],
            pelvis_angles(episode["reference_root_quat_wxyz"]),
        )
    )
    return obs, target


def new_config_path(name):
    if not name.isidentifier():
        raise ValueError("Use a simple new fit name")
    path = Path("motion_models/config", name + ".yaml")
    if path.exists():
        raise FileExistsError(path)
    return path


def write_training_config(path, records):
    config = read_yaml_config(Path("motion_models/config/approach_terminal_v1.yaml"))
    config["dataset"] = path.stem
    for record in records:
        config["training"]["label_intervals_s"][record["collection"]] = [0, record["label_end_s"] + 1e-7]
    with path.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
