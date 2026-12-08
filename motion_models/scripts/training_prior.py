"""Resolve the initialization weights that masked-flow training starts from."""

import argparse
import hashlib
import os
from pathlib import Path

from common.scripts.config import read_yaml_config
from common.scripts.workspace import WORKSPACE_ROOT as WORKSPACE
DEFAULT_CONFIG = WORKSPACE / "motion_models/config/config.yaml"


def resolve_prior(config_path=DEFAULT_CONFIG, override=None, workspace=WORKSPACE):
    """Return the absolute prior path: the override if given, else the config's `prior`.

    A relative path is resolved from the workspace root. When the config also gives
    `prior_sha256`, the configured file must match it; an override is not checked.
    """
    expected_sha256 = None
    if override:
        candidate = Path(override)
    else:
        config = read_yaml_config(config_path)
        if not config.get("prior"):
            raise ValueError(f"{config_path}: set 'prior' to the training initialization weights")
        candidate = Path(config["prior"])
        expected_sha256 = config.get("prior_sha256")

    if not candidate.is_absolute():
        candidate = Path(workspace) / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Training prior not found: {candidate}")

    if expected_sha256:
        actual_sha256 = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(f"{candidate}: sha256 {actual_sha256} does not match prior_sha256 {expected_sha256}")
    return candidate


def main():
    parser = argparse.ArgumentParser(description="Print the training prior path. MOTION_PRIOR overrides the config.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        prior = resolve_prior(args.config, os.environ.get("MOTION_PRIOR"))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(prior)


if __name__ == "__main__":
    main()
