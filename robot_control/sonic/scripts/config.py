"""Read-only launch configuration and path validation; importing starts nothing."""

import os
import pathlib

from execution_backend.scripts.config import read_yaml_config
from execution_backend.sim.scripts.connection import load_sim_settings
from execution_backend.sim.scripts.runtime import load_sonic_profile

BOOTSTRAP_FILES = (
    "body_pos.csv",
    "body_quat.csv",
    "joint_pos.csv",
    "joint_vel.csv",
    "body_lin_vel.csv",
    "body_ang_vel.csv",
    "metadata.txt",
)


def resolve_relative_path(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected nonempty relative path")
    file_path = pathlib.Path(value)
    if file_path.is_absolute():
        raise ValueError("Use workspace-relative paths")
    file_path = (root / file_path).resolve()
    if not file_path.is_relative_to(root.resolve()):
        raise ValueError("Path leaves workspace")
    return file_path


def load_configuration(
    workspace, backend_path=None, sonic_path=None, bootstrap_override=None
):
    root = workspace.resolve()
    backend = load_sim_settings(root, backend_path)
    sonic = read_yaml_config(
        sonic_path or root / "robot_control/sonic/config/config.yaml"
    )
    settings = load_sonic_profile(root)
    stream_settings = sonic["reference_stream"]
    if (
        stream_settings["host"] != "127.0.0.1"
        or type(stream_settings["port"]) is not int
        or not 1 <= stream_settings["port"] <= 65535
    ):
        raise ValueError("Invalid local ZMQ endpoint")
    dependency_root = resolve_relative_path(root, sonic["dependency_root"])
    expected = resolve_relative_path(
        root, "third_party/GR00T-WholeBodyControl/gear_sonic_deploy"
    )
    if dependency_root != expected:
        raise ValueError("Use the registered third_party SONIC dependency")
    paths = {
        setting_name: resolve_relative_path(dependency_root, sonic[setting_name])
        for setting_name in ["executable", "encoder", "decoder", "observation_config"]
    }
    paths["dds_config"] = resolve_relative_path(root, backend["dds"]["config"])
    errors = [
        str(file_path) + ": missing file"
        for file_path in paths.values()
        if not file_path.is_file()
    ]
    if paths["executable"].is_file() and not os.access(paths["executable"], os.X_OK):
        errors.append("SONIC binary is not executable")
    value = (
        bootstrap_override
        if bootstrap_override is not None
        else sonic["bootstrap_motion_root"]
    )
    bootstrap = resolve_relative_path(root, value) if value is not None else None
    pending = []
    if bootstrap is None:
        pending.append(
            "Bootstrap reference has not been supplied by Sim Backend; bundled moving example motions are not selected automatically."
        )
    elif not bootstrap.is_dir() or not any(
        file_path.is_dir()
        and all((file_path / name).is_file() for name in BOOTSTRAP_FILES)
        for file_path in bootstrap.iterdir()
    ):
        errors.append("Bootstrap root must contain a complete SONIC motion directory")
    return {
        "root": root,
        "backend": backend,
        "runtime": settings,
        "sonic": sonic,
        "paths": paths,
        "bootstrap": bootstrap,
        "errors": errors,
        "pending": pending,
    }
