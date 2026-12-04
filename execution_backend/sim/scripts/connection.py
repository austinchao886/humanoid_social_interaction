"""Simulation DDS settings shared by MuJoCo and SONIC."""

import os
import re

from execution_backend.scripts.config import read_yaml_config


def load_sim_settings(workspace, path=None):
    backend = read_yaml_config(
        path or workspace / "execution_backend/sim/config/config.yaml"
    )
    if backend["mode"] != "sim" or backend["dds"]["interface"] != "lo":
        raise ValueError("First launcher supports isolated loopback simulation only")
    dds_settings = backend["dds"]
    if (
        type(dds_settings["domain"]) is not int
        or not 1 <= dds_settings["domain"] <= 232
    ):
        raise ValueError("Invalid DDS domain")
    for setting_name in ["lowstate_topic", "lowcmd_topic", "secondary_imu_topic"]:
        if not isinstance(dds_settings[setting_name], str) or not re.fullmatch(
            r"[A-Za-z0-9_/.-]+", dds_settings[setting_name]
        ):
            raise ValueError("Invalid DDS topic")
    return backend


def dds_environment(settings, xml_path):
    return {
        "SONIC_DDS_DOMAIN": str(settings["domain"]),
        "DDS_DOMAIN": str(settings["domain"]),
        "SONIC_INTERFACE": settings["interface"],
        "DDS_INTERFACE": settings["interface"],
        "SONIC_LOWSTATE_TOPIC": settings["lowstate_topic"],
        "SONIC_LOWCMD_TOPIC": settings["lowcmd_topic"],
        "SONIC_SECONDARY_IMU_TOPIC": settings["secondary_imu_topic"],
        "CYCLONEDDS_URI": f"file://{xml_path}",
    }


def configure_sim_dds(workspace, backend):
    """Use the backend's DDS profile for processes started from the workspace."""
    xml_path = (workspace / backend["dds"]["config"]).resolve(strict=True)
    os.environ.update(dds_environment(backend["dds"], xml_path))
    return xml_path
