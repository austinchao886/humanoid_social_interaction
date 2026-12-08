"""Run one independent stationary-visitor trial with a candidate Motion Model."""

import argparse
import subprocess
from pathlib import Path
import yaml

from evaluation.scripts.run_daily_approach import ROOT, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("variant")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("repeat", type=int, choices=(1, 2))
    args = parser.parse_args()
    out = args.bundle.resolve()
    if out.parent != ROOT / "evaluation/outputs" or not args.variant.isidentifier():
        raise ValueError("Use an output bundle under evaluation/outputs and a simple variant name")
    checkpoint = args.checkpoint.resolve().relative_to(ROOT)
    out.mkdir(exist_ok=True)
    config = settings("static_front")
    config.update(checkpoint=str(checkpoint), record_motion_signals=True)
    path = out / f"{args.variant}_static_front_{args.repeat}.yaml"
    with path.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    with path.with_suffix(".log").open("x") as log:
        subprocess.run(
            ["bash", "evaluation/run_files/evaluate.sh", "--config", str(path.relative_to(ROOT))],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    main()
