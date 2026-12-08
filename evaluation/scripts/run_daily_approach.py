"""Run everyday approach scenarios with the fixed cached-heading runtime."""

import argparse
import subprocess
from pathlib import Path

import yaml

from data_collection.scripts.approach_route import pilot_settings

ROOT = Path(__file__).resolve().parents[2]
CASES = ("static_front", "static_oblique", "mutual_front", "mutual_oblique", "near_hold", "follow")
CHECKPOINT = "motion_models/outputs/approach_native_round1/final.pt"


def settings(case):
    data = yaml.safe_load((ROOT / "data_collection/config/config.yaml").read_text())
    near = case in ("near_hold", "follow")
    mutual = case.startswith("mutual")
    motion = "away" if case == "follow" else "incoming" if mutual else "hold"
    pilot = pilot_settings(data, "g" if near else "h", motion)
    if case.endswith("front"):
        pilot.update(initial_distance_m=2.0, bearing_deg=0)
    if mutual:
        pilot.update(walk_start_s=0.0, walk_end_s=5.0)
    pilot["route_id"] = case
    return dict(
        checkpoint=CHECKPOINT,
        scene=pilot["scene"],
        duration_s=pilot["duration_s"],
        skills=[dict(time_s=0.0, skill="approach_visitor")],
        visitor=dict(position_xy_m=[0, 0], yaw_keyframes_deg=[[0, 0]]),
        scenario=case,
        pilot=pilot,
        replan_ticks=20,
        pelvis_yaw_study="model",
        resend_cached_window=True,
        keep_cached_heading=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("repeat", type=int, choices=(1, 2))
    args = parser.parse_args()
    out = args.bundle.resolve()
    if out.parent != ROOT / "evaluation/outputs":
        raise ValueError("Use a bundle directly under evaluation/outputs")
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.case}_{args.repeat}"
    path = out / (prefix + ".yaml")
    with path.open("x") as stream:
        yaml.safe_dump(settings(args.case), stream, sort_keys=False)
    with (out / (prefix + ".log")).open("x") as log:
        subprocess.run(
            ["bash", "evaluation/run_files/evaluate.sh", "--config", str(path.relative_to(ROOT))],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    main()
