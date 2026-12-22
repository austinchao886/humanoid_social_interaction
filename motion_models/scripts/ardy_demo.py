"""Launch the pinned ARDY browser demo with the PyTorch backend."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def launch(root, args):
    directory = root / "third_party" / "ardy"
    script = directory / "scripts" / "run_demo.py"
    if not script.is_file():
        raise SystemExit("Missing ARDY. Run bash motion_models/run_files/setup_ardy.sh")
    command = [sys.executable, str(script)]
    if not args.compile:
        command.append("--no-compile")
    os.chdir(directory)
    os.execv(sys.executable, command)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=False,
        help="Use --compile for TensorRT (separate install), --no-compile for PyTorch.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    launch(ROOT, parse_args())
