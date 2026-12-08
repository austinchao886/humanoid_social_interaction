"""Run the cached and new-only publication treatments from archived paired starts."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "evaluation/experiments/approach_cache_resend_v1"
PRIOR_INPUTS = ROOT / "evaluation/experiments/approach_pelvis_yaw_v1/inputs"


def config_for(start, repeat):
    prefix = json.loads((STUDY / "prefixes.json").read_text())[f"{start}_{repeat}"]
    if hashlib.sha256((ROOT / prefix["path"]).read_bytes()).hexdigest() != prefix["sha256"]:
        raise ValueError("Archived starting state has a different checksum")
    cfg = yaml.safe_load((PRIOR_INPUTS / f"current_{start}.yaml").read_text())
    cfg["pelvis_yaw_study"] = "model"
    cfg["paired_start"]["source"] = prefix["path"]
    return cfg


def main(directory, start, repeat, *, cached_heading=False):
    directory = directory.resolve()
    if directory.parent != ROOT / "evaluation/outputs":
        raise ValueError("Choose a comparison bundle directly under evaluation/outputs")
    directory.mkdir(parents=True, exist_ok=True)
    cfg = config_for(start, repeat)
    modes = ("reset", "keep") if cached_heading else ("resend", "fresh")
    for mode in modes:
        cfg["resend_cached_window"] = cached_heading or mode == "resend"
        if cached_heading:
            cfg["keep_cached_heading"] = mode == "keep"
        name = f"{mode}_{start}_{repeat}"
        path = directory / f"{name}.yaml"
        with path.open("x") as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
        with (directory / f"{name}.log").open("x") as log:
            subprocess.run(
                [
                    "bash",
                    "evaluation/run_files/evaluate.sh",
                    "--config",
                    str(path.relative_to(ROOT)),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("start", choices=("A", "B"))
    parser.add_argument("repeat", type=int, choices=(1, 2))
    parser.add_argument("--cached-heading", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.start, args.repeat, cached_heading=args.cached_heading)
