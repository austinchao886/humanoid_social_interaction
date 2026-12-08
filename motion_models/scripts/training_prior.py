"""Resolve the initialization weights that masked-flow training starts from."""

import argparse
import os
from pathlib import Path

import yaml

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = WORKSPACE / "motion_models/config/config.yaml"


def resolve_prior(config_path=DEFAULT_CONFIG, override=None, workspace=WORKSPACE):
    """Return the absolute prior path: the override if given, else the config's `prior`.

    A relative path is resolved from the workspace root.
    """
    if override:
        candidate = Path(override)
    else:
        config = yaml.safe_load(Path(config_path).read_text())
        if not config or not config.get("prior"):
            raise ValueError(f"{config_path}: set 'prior' to the training initialization weights")
        candidate = Path(config["prior"])

    if not candidate.is_absolute():
        candidate = Path(workspace) / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Training prior not found: {candidate}")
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
