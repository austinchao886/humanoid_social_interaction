"""Inspect and prepare the shared simulation container without launching control."""

import argparse
import grp
import json
import os
import pwd
import re
import socket
import subprocess
import sys
from pathlib import Path

from execution_backend.scripts.config import read_yaml_config
from execution_backend.sim.scripts.connection import dds_environment, load_sim_settings

WORKSPACE_LABEL = "humanoid_motion.workspace"
VENDOR_SOURCE = "third_party/GR00T-WholeBodyControl"
X11_SOCKETS = "/tmp/.X11-unix"
CONTAINER_XAUTHORITY = "/tmp/host.xauth"


def load_sonic_profile(workspace):
    profile = read_yaml_config(workspace / "docker/config/config.yaml")["sonic"]
    for key, pattern in {
        "container": r"[A-Za-z0-9][A-Za-z0-9_.-]*",
        "image": r"[A-Za-z0-9][A-Za-z0-9_./:@-]*",
        "image_id": r"sha256:[0-9a-f]{64}",
    }.items():
        value = profile[key]
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise ValueError(f"Invalid sonic Docker setting: {key}")
    if profile["network"] != "none":
        raise ValueError("SONIC simulation requires isolated loopback networking")
    if profile["gpus"] != "all":
        raise ValueError("Only the existing all-GPU runtime profile is supported")
    mounts = profile["mounts"]
    if not isinstance(mounts, dict) or "." not in mounts or VENDOR_SOURCE not in mounts:
        raise ValueError("Configure both workspace and vendor mounts for SONIC")
    for source, destination in mounts.items():
        if Path(source).is_absolute() or ".." in Path(source).parts:
            raise ValueError(f"Expected a workspace-relative mount source: {source}")
        if not Path(destination).is_absolute() or ".." in Path(destination).parts:
            raise ValueError(
                f"Expected an absolute container mount path: {destination}"
            )
    if profile["workdir"] != mounts["."]:
        raise ValueError("The SONIC shell must open at the mounted workspace root")
    desktop = profile["x11"]
    if not re.fullmatch(r":[0-9]+(?:\.[0-9]+)?", desktop["display"]):
        raise ValueError("Choose a local Linux display such as :1 for sonic.x11.display")
    authority = Path(desktop["authority"])
    if not authority.is_absolute() or "," in str(authority):
        raise ValueError("Use an absolute Xauthority file path without commas")
    return profile


def workspace_mounts(workspace, settings):
    return [
        (str(workspace / source), destination)
        for source, destination in settings["mounts"].items()
    ]


def x11_mounts(settings):
    return [
        (X11_SOCKETS, X11_SOCKETS),
        (settings["x11"]["authority"], CONTAINER_XAUTHORITY),
    ]


def x11_environment(settings):
    return [
        f"DISPLAY={settings['x11']['display']}",
        f"XAUTHORITY={CONTAINER_XAUTHORITY}",
        f"XAUTHLOCALHOSTNAME={socket.gethostname()}",
    ]


def build_create_command(workspace: Path, settings: dict) -> list[str]:
    """Describe container creation; constructing this list performs no operation."""
    command = [
        "docker",
        "run",
        "--pull=never",
        "--rm=false",
        "-d",
        "--name",
        settings["container"],
        "--label",
        f"{WORKSPACE_LABEL}={workspace}",
        "--network",
        settings["network"],
        "--ipc",
        "private",
        "--gpus",
        settings["gpus"],
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--workdir",
        settings["workdir"],
        "--env",
        f"HUMANOID_SONIC_VENV={settings['virtual_env']}",
    ]
    for host_path, container_path in workspace_mounts(workspace, settings):
        if "," in host_path:
            raise ValueError("Docker mount path cannot contain a comma")
        command.extend(["--mount", f"type=bind,src={host_path},dst={container_path}"])
    for setting in x11_environment(settings):
        command.extend(["--env", setting])
    for source, destination in x11_mounts(settings):
        command.extend(["--mount", f"type=bind,src={source},dst={destination},readonly"])
    command.extend(["--entrypoint", "/bin/sleep", settings["image"], "infinity"])
    return command


def read_docker_object(arguments, run=subprocess.run):
    """Read one Docker inspect result, returning a useful error on failure."""
    result = run(["docker", *arguments], capture_output=True, text=True)
    if result.returncode:
        return None, result.stderr.strip()
    try:
        return json.loads(result.stdout)[0], None
    except (ValueError, IndexError, KeyError):
        return None, "Invalid Docker inspect response"


def inspect_runtime(workspace: Path, settings: dict, run=subprocess.run) -> dict:
    """Read image/container metadata without creating or starting anything."""
    errors = []
    image, error = read_docker_object(["image", "inspect", settings["image"]], run)
    if image is None:
        errors.append(f"Existing simulation image unavailable: {error}")
    elif image["Id"] != settings["image_id"]:
        errors.append("Simulation image tag no longer matches the pinned image ID")

    result = run(
        [
            "docker",
            "ps",
            "-a",
            "--filter",
            f"name=^/{settings['container']}$",
            "--format",
            "{{.Names}}",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        errors.append(f"Cannot inspect Docker containers: {result.stderr.strip()}")
        return {
            "image_available": image is not None,
            "container": None,
            "errors": errors,
        }

    container = None
    if result.stdout.strip():
        container, error = read_docker_object(["inspect", settings["container"]], run)
        if container is None:
            errors.append(f"Container inspect failed: {error}")
        else:
            if container["Image"] != settings["image_id"]:
                errors.append("Existing container uses a different image")
            if container["HostConfig"].get("NetworkMode") != "none":
                errors.append("Existing container is not network-isolated")
            labels = container["Config"].get("Labels") or {}
            if labels.get(WORKSPACE_LABEL) != str(workspace):
                errors.append("Existing container is not owned by this workspace")
            actual_mounts = {
                (mount["Source"], mount["Destination"])
                for mount in container["Mounts"]
                if mount["Type"] == "bind"
            }
            if not set(workspace_mounts(workspace, settings)) <= actual_mounts:
                errors.append(
                    "Existing container has different workspace/vendor mounts"
                )
            readonly_mounts = {
                (mount["Source"], mount["Destination"])
                for mount in container["Mounts"]
                if mount["Type"] == "bind" and mount.get("RW") is False
            }
            environment = container["Config"].get("Env") or []
            if not (set(x11_mounts(settings)) <= readonly_mounts
                    and set(x11_environment(settings)) <= set(environment)):
                errors.append("Recreate the workspace container with its configured desktop X11 settings")
    return {
        "image_available": image is not None,
        "container": container,
        "errors": errors,
    }


def ensure_running(
    workspace: Path, settings: dict, inspection: dict, run=subprocess.run
):
    """Create/resume only the already-validated workspace-owned runtime."""
    if inspection["errors"]:
        raise ValueError("; ".join(inspection["errors"]))
    container = inspection["container"]
    if container is None:
        try:
            run(
                build_create_command(workspace, settings),
                check=True,
                capture_output=True,
                text=True,
            )
            return
        except subprocess.CalledProcessError as error:
            # Another terminal may have created the same container in the meantime.
            latest = inspect_runtime(workspace, settings, run)
            if latest["errors"] or latest["container"] is None:
                raise ValueError(error.stderr or str(error)) from error
            container = latest["container"]
    if not container["State"]["Running"]:
        run(
            ["docker", "start", settings["container"]],
            check=True,
            capture_output=True,
            text=True,
        )


def prepare_shell_user(container, run):
    """Map the host IDs to a named account inside this container."""
    uid = os.getuid()
    gid = os.getgid()
    setup_script = Path(__file__).resolve().parents[3] / "docker/run_files/ensure_shell_user.sh"
    result = run(
        [
            "docker",
            "exec",
            "-i",
            "--user",
            "0:0",
            "--workdir",
            "/",
            container,
            "/usr/bin/flock",
            "/run/humanoid-shell-user.lock",
            "/bin/sh",
            "-s",
            "--",
            pwd.getpwuid(uid).pw_name,
            str(uid),
            grp.getgrgid(gid).gr_name,
            str(gid),
        ],
        input=setup_script.read_text(),
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(
            f"Could not prepare the container account: {result.stderr.strip()}"
        )
    name, _, mapped_uid, _, _, home_dir, _ = result.stdout.strip().split(":")
    if mapped_uid != str(uid) or not Path(home_dir).is_absolute():
        raise ValueError(
            "Container account does not match the host UID or has an invalid home"
        )
    return {"USER": name, "LOGNAME": name, "HOME": home_dir}


def enter_shell(workspace, run=subprocess.run, *, mujoco_gui=False):
    settings = load_sonic_profile(workspace)
    backend = load_sim_settings(workspace)
    xml_path = Path(backend["dds"]["config"])
    if (
        xml_path.is_absolute()
        or ".." in xml_path.parts
        or not (workspace / xml_path).is_file()
    ):
        raise ValueError(f"Invalid DDS configuration path: {xml_path}")
    environment = dds_environment(backend["dds"], Path(settings["workdir"]) / xml_path)
    environment["HUMANOID_MOTION_PROFILE"] = "sonic"
    inspection = inspect_runtime(workspace, settings, run)
    ensure_running(workspace, settings, inspection, run)

    environment.update(prepare_shell_user(settings["container"], run))
    command = [
        "docker",
        "exec",
        "-it",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--workdir",
        settings["workdir"],
    ]
    for name, value in environment.items():
        command.extend(["--env", f"{name}={value}"])
    command.append(settings["container"])
    if mujoco_gui:
        command.extend([f"{settings['virtual_env']}/bin/python3", "-m", "execution_backend.sim.scripts.simulator", "--gui"])
        return run(command).returncode
    # Use the image's existing Python environment for both MuJoCo and SONIC tools.
    command.extend(
        [
            "bash",
            "-c",
            'source "$1/bin/activate" && exec bash -i',
            "bash",
            settings["virtual_env"],
        ]
    )
    return run(command).returncode


def main():
    parser = argparse.ArgumentParser(
        description="Enter a shell in the shared SONIC container."
    )
    parser.add_argument(
        "--mujoco-gui", action="store_true",
        help="Start the MuJoCo viewer on the workstation desktop",
    )
    args = parser.parse_args()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print(
            "Open an interactive terminal to enter the SONIC container.",
            file=sys.stderr,
        )
        return 1
    workspace = Path(__file__).resolve().parents[3]
    try:
        return enter_shell(workspace, mujoco_gui=args.mujoco_gui)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
