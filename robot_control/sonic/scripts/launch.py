#!/usr/bin/env python3
"""Prepare SONIC commands and hand its native keyboard interface to the operator."""

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys
import uuid

from execution_backend.sim.scripts import runtime
from execution_backend.sim.scripts.connection import dds_environment
from robot_control.sonic.scripts.config import load_configuration
from common.scripts.workspace import WORKSPACE_ROOT as WORKSPACE


def inside_sonic_container(workspace, workdir):
    mounted = workspace == pathlib.Path(workdir)
    if os.environ.get("HUMANOID_MOTION_PROFILE") == "sonic":
        if not mounted:
            raise ValueError("The SONIC shell must use the configured workspace mount")
        return True
    # Plain docker exec and byobu shells can lack the entry script's profile.
    return mounted and pathlib.Path("/.dockerenv").is_file()


def container_path(configuration, path):
    relative_path = path.relative_to(configuration["root"])
    return str(pathlib.Path(configuration["runtime"]["mounts"]["."]) / relative_path)


def build_controller_environment(configuration):
    """Use the Backend's DDS settings without duplicating them in SONIC config."""
    environment = dds_environment(
        configuration["backend"]["dds"],
        container_path(configuration, configuration["paths"]["dds_config"]),
    )
    vendor = configuration["runtime"]["mounts"][runtime.VENDOR_SOURCE]
    environment["LD_LIBRARY_PATH"] = (
        "/opt/onnxruntime/lib:/usr/local/cuda/lib64:"
        f"{vendor}/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64:"
        "/lib/x86_64-linux-gnu"
    )
    return environment


def build_controller_command(configuration, logs_directory, *, simulation_planner=None):
    """Build native SONIC arguments; do not select an example motion implicitly."""
    settings = configuration["sonic"]
    paths = configuration["paths"]
    bootstrap_path = configuration["bootstrap"]
    bootstrap_argument = (
        container_path(configuration, bootstrap_path)
        if bootstrap_path
        else "<backend-bootstrap-motion-root>"
    )
    command = [
        container_path(configuration, paths["executable"]),
        configuration["backend"]["dds"]["interface"],
        container_path(configuration, paths["decoder"]),
        bootstrap_argument,
        "--obs-config",
        container_path(configuration, paths["observation_config"]),
        "--encoder-file",
        container_path(configuration, paths["encoder"]),
        "--input-type",
        "zmq_manager" if simulation_planner else "zmq",
        "--output-type",
        "zmq",
        "--zmq-host",
        settings["reference_stream"]["host"],
        "--zmq-port",
        str(settings["reference_stream"]["port"]),
        "--disable-crc-check",
    ]
    if simulation_planner:
        command.extend(["--planner-file", str(simulation_planner)])
    if settings["csv_logs"]:
        command.extend(["--enable-csv-logs", "--logs-dir", logs_directory])
    return command


def build_exec_command(configuration, logs_directory):
    command = ["docker", "exec", "-it"]
    for name, value in build_controller_environment(configuration).items():
        command.extend(["--env", f"{name}={value}"])
    command.append(configuration["runtime"]["container"])
    command.extend(build_controller_command(configuration, logs_directory))
    return command


def check_configuration(configuration, run=subprocess.run, in_container=False):
    """Return a read-only report; no container creation, logs or control startup."""
    workspace = configuration["root"]
    settings = configuration["runtime"]
    errors = list(configuration["errors"])
    if not in_container:
        inspection = runtime.inspect_runtime(workspace, settings, run)
        errors.extend(inspection["errors"])
    status = "configuration_valid"
    if errors:
        status = "failed"
    elif configuration["pending"]:
        status = "pending_backend"
    report = {
        "status": status,
        "errors": errors,
        "pending": configuration["pending"],
        "dds": configuration["backend"]["dds"],
        "image": settings["image"],
        "note": (
            "File/image/config checks only; shared libraries, simulator LowState "
            "and end-to-end control are not verified by check."
        ),
    }
    logs_directory = settings["workdir"] + "/robot_control/runtime/<session>/controller"
    if in_container:
        report["interactive_command"] = build_controller_command(
            configuration, logs_directory
        )
    else:
        container = inspection["container"]
        report.update(
            {
                "container_exists": container is not None,
                "container_running": bool(container and container["State"]["Running"]),
                "create_if_needed": runtime.build_create_command(workspace, settings),
                "interactive_command": build_exec_command(
                    configuration, logs_directory
                ),
            }
        )
    return report


def start_controller(
    configuration, run=subprocess.run, interactive=None, in_container=False
):
    """Explicitly start the terminal session, preserving native manual controls."""
    if interactive is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if not interactive:
        raise ValueError(
            "start requires an interactive terminal; native SONIC keyboard input is not automated"
        )
    if configuration["errors"] or configuration["pending"]:
        raise ValueError("; ".join(configuration["errors"] + configuration["pending"]))

    workspace = configuration["root"]
    settings = configuration["runtime"]
    if not in_container:
        inspection = runtime.inspect_runtime(workspace, settings, run)
        runtime.ensure_running(workspace, settings, inspection, run)

    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
    logs_directory = workspace / "robot_control/runtime" / session_id / "controller"
    logs_directory.mkdir(parents=True)
    launch_record = {
        "session": session_id,
        "environment": build_controller_environment(configuration),
        "command": build_controller_command(
            configuration, container_path(configuration, logs_directory)
        ),
        "operator_workflow": (
            "Wait for Init Done, press ], wait for CONTROL, press Enter for streaming; "
            "use native O to stop."
        ),
    }
    (logs_directory.parent / "launch.json").write_text(
        json.dumps(launch_record, indent=2) + "\n"
    )

    # Inherit the terminal directly: no automatic keys or extra control state machine.
    if in_container:
        return run(
            launch_record["command"],
            env={**os.environ, **launch_record["environment"]},
        ).returncode
    return run(
        build_exec_command(configuration, container_path(configuration, logs_directory))
    ).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "start"])
    parser.add_argument("--backend-config", type=pathlib.Path)
    parser.add_argument("--sonic-config", type=pathlib.Path)
    parser.add_argument(
        "--bootstrap-motion-root",
        help="Workspace-relative bootstrap reference root; never guessed from examples",
    )
    arguments = parser.parse_args()
    try:
        configuration = load_configuration(
            WORKSPACE,
            arguments.backend_config,
            arguments.sonic_config,
            arguments.bootstrap_motion_root,
        )
        in_container = inside_sonic_container(WORKSPACE, configuration["runtime"]["workdir"])
        if arguments.action == "check":
            report = check_configuration(configuration, in_container=in_container)
            print(json.dumps(report, indent=2))
            if report["errors"]:
                return 1
            return 2 if report["pending"] else 0
        return start_controller(configuration, in_container=in_container)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
