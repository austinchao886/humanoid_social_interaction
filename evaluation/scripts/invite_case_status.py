"""Check whether a completed invitation trial still matches its requested inputs."""

import argparse
from pathlib import Path

from common.scripts.config import read_yaml_config
from common.scripts.json_files import read_json
from data_collection.scripts.validation.validate_dataset import sha256_file


def is_complete(config_path: Path, log_path: Path) -> bool:
    try:
        lines = log_path.read_text().splitlines()
        if not lines or not lines[-1].startswith("Video: "):
            return False
        movie = Path(lines[-1].removeprefix("Video: "))
        trial = movie.parent / "trial.json"
        if not movie.is_file() or not trial.is_file():
            return False
        settings = read_yaml_config(config_path)
        info = read_json(trial)
        return (info["settings"] == settings
                and info["demonstration_sha256"] == sha256_file(Path(settings["demonstration_reference"])))
    except (OSError, ValueError, KeyError, TypeError):
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if is_complete(args.config, args.log) else 1)
