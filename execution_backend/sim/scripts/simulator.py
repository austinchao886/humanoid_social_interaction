"""Run SONIC's G1 MuJoCo simulator with the scene selected by the Sim Backend."""

import argparse
import os
import threading
from pathlib import Path

from common.scripts.sonic_python import use_sonic_python
from common.scripts.workspace import WORKSPACE_ROOT as WORKSPACE


# The Unitree bridge bundled with SONIC uses these topic names internally.
SONIC_TOPICS = {
    "lowstate_topic": "rt/lowstate",
    "secondary_imu_topic": "rt/secondary_imu",
    "lowcmd_topic": "rt/lowcmd",
}


def resolve_scene(scene):
    path = Path(scene)
    if path.is_absolute():
        raise ValueError("Use a workspace-relative scene path")
    resolved = (WORKSPACE / path).resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"Expected a scene file: {scene}")
    return resolved


def prepare_sim_config(*, scene, output_dir):
    """Save the effective backend settings shared by the simulator and controller."""
    import yaml
    from execution_backend.sim.scripts.connection import load_sim_settings

    resolve_scene(scene)
    settings = load_sim_settings(WORKSPACE)
    settings["scene"] = str(scene)
    path = output_dir / "backend.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def create_simulator(config_path=None, *, gui=False):
    """Build the configured SONIC simulator so a caller can own the physics loop."""
    from execution_backend.sim.scripts.connection import configure_sim_dds, load_sim_settings

    if gui and not os.environ.get("DISPLAY"):
        raise ValueError("The viewer needs DISPLAY. Enter sonic_tracker or pass --headless.")
    backend = load_sim_settings(WORKSPACE, config_path)
    dds = backend["dds"]
    for setting, topic in SONIC_TOPICS.items():
        if dds[setting] != topic:
            raise ValueError(f"SONIC's G1 bridge requires {setting} to be {topic!r}")

    scene = resolve_scene(backend["scene"])
    dds_xml = configure_sim_dds(WORKSPACE, backend)

    from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
    from gear_sonic.utils.mujoco_sim.simulator_factory import SimulatorFactory

    from unitree_sdk2py.core import channel

    # The bundled SDK passes its own XML template to CycloneDDS when given an
    # interface. Use the same loopback discovery profile as external readers.
    channel.ChannelConfigHasInterface = dds_xml.read_text(encoding="utf-8")

    options = SimLoopConfig(interface="sim", enable_onscreen=gui)
    settings = options.load_wbc_yaml()
    settings["ROBOT_SCENE"] = str(scene)
    settings["DOMAIN_ID"] = dds["domain"]
    settings["INTERFACE"] = dds["interface"]

    print(f"Loading {scene}", flush=True)
    simulator = SimulatorFactory.create_simulator(settings, onscreen=gui)
    print(
        f"G1 simulation running on DDS domain {dds['domain']} ({dds['interface']}).",
        flush=True,
    )
    return simulator


def run_simulator(config_path=None, *, gui=False):
    simulator = create_simulator(config_path, gui=gui)
    simulator.start()
    if gui:
        # MuJoCo 3.3 launches its passive viewer on a daemon thread. close()
        # signals that thread; let it release GLFW before Python finalizes.
        for thread in threading.enumerate():
            if thread.name.endswith("(_launch_internal)"):
                thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--gui", dest="gui", action="store_true", help="Open the MuJoCo viewer (default)")
    display.add_argument("--headless", dest="gui", action="store_false", help="Run without a viewer")
    parser.set_defaults(gui=True)
    parser.add_argument("--config", type=Path, help="Alternative Sim Backend YAML")
    args = parser.parse_args()
    use_sonic_python("execution_backend.sim.scripts.simulator")
    try:
        run_simulator(args.config, gui=args.gui)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Simulator configuration or scene error: {error}\n")


if __name__ == "__main__":
    main()
