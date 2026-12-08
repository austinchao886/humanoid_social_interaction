"""Read workspace YAML settings."""

from pathlib import Path

import yaml


def read_yaml_config(path):
    """Return the mapping in a YAML file, or raise ValueError naming the file."""
    path = Path(path)
    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error

    if not isinstance(settings, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return settings
