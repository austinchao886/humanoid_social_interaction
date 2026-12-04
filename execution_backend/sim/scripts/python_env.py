"""Choose the workspace's SONIC interpreter for simulation CLI commands."""

import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3]


def use_sonic_python(module_name):
    """Restart this CLI in the configured venv when a container shell uses system Python."""
    if not Path("/.dockerenv").is_file():
        return

    try:
        from execution_backend.scripts.config import read_yaml_config
    except ModuleNotFoundError as error:
        if error.name != "yaml":
            raise
        # A pristine image's system Python may lack the workspace YAML reader.
        location = os.environ.get("HUMANOID_SONIC_VENV")
        if not location:
            raise SystemExit(
                "Open the shell with docker/run_files/run_sonic.sh to load the SONIC Python environment."
            ) from error
    else:
        profile = read_yaml_config(WORKSPACE / "docker/config/config.yaml")["sonic"]
        location = profile["virtual_env"]

    venv = Path(location)
    interpreter = venv / "bin/python3"
    if (
        not venv.is_absolute()
        or not (venv / "pyvenv.cfg").is_file()
        or not os.access(interpreter, os.X_OK)
    ):
        raise SystemExit(f"SONIC virtual_env is missing or invalid: {venv}")
    if Path(sys.prefix).resolve() != venv.resolve():
        os.execv(interpreter, [str(interpreter), "-m", module_name, *sys.argv[1:]])
