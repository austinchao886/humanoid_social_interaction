"""Build native-round training inputs and count the windows used by the model."""

import json
from pathlib import Path

import numpy as np
import yaml

from motion_models.scripts.masked_flow import (
    conditioning_at, episode_observations, observation_masks, pelvis_angles, schedule_for,
)
from motion_models.scripts.train_masked_flow import read_episodes
from common.scripts.config import read_yaml_config


def approach_mask(state):
    spec = state["masked_policy"]
    return observation_masks(spec["masks"], spec["version"])


def paired_targets(state, mask, core, meta):
    t = core["time_s"]
    root = np.column_stack([core["measured_root_position_m"], core["measured_root_quat_wxyz"]])
    vel = np.column_stack([core["measured_root_lin_vel_m_s"], core["measured_root_ang_vel_rad_s"]])
    cond = conditioning_at(t, schedule_for(meta["skill_schedule"]))
    x, _ = episode_observations(
        core["measured_joint_pos_rad"],
        core["measured_joint_vel_rad_s"],
        root,
        vel,
        core["visitor_position_xy_m"][:, 0],
        t,
        cond,
        state["mean_x"].numpy(),
        mask,
    )
    y = np.column_stack(
        [core["reference_joint_pos_rad"], pelvis_angles(core["reference_root_quat_wxyz"])]
    )
    return x, y


def write_fit_inputs(state, mask, selection, rows, output):
    config = read_yaml_config(Path("motion_models/config/config.yaml"))
    config.update(dataset=selection.name, skills=["approach_visitor"])
    config.pop("profiles", None)
    settings = config["training"]
    settings.update(steps=400, batch_size=64, sample_stride=2, flow_learning_rate=0.00002)
    settings["label_intervals_s"] = {
        r["collection_id"]: ([3.5, 16.4] if "left" in r["collection_id"] else [6.0, 13.9])
        for r in rows
        if r["collection_id"].startswith("native_r1_")
    }
    (output / "training.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    pools, _ = read_episodes(state, settings, mask, selection / "manifest.jsonl")
    (output / "windows.json").write_text(
        json.dumps({k: len(v[0]) for k, v in pools.items()}, indent=2) + "\n"
    )
