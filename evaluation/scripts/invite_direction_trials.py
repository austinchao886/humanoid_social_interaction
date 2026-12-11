"""Prepare checkpoint-only invitation trials on seen and unseen semicircle stations."""
import argparse
from pathlib import Path

import yaml

from common.scripts.workspace import WORKSPACE_ROOT as ROOT
from evaluation.scripts.invite_semicircle import geometry, write_invite_scene


def prepare(output, checkpoint):
    output.mkdir(parents=True, exist_ok=True)
    for side in ("left", "right"):
        for station, radius in ((45., 1.16), (22.5, 1.16), (52.5, 1.16), (22.5, .85), (22.5, 1.60)):
            nominal_start, target = geometry(station, side, radius)
            stem = f"{side}_{int(station*10)}_{int(round(100*radius))}"
            scene = output / f"{stem}.xml"
            write_invite_scene(scene, nominal_start)
            settings = dict(
                standing_hand_policy=True, checkpoint=str(checkpoint), turn_side=side,
                scene=str(scene.relative_to(ROOT)), record_footfalls=True, duration_s=7,
                skills=[dict(time_s=0, skill="invite_to_exhibit")],
                visitor=dict(position_xy_m=[.9,0], yaw_keyframes_deg=[[0,180]]),
                invite_evaluation=dict(station_deg=station, radius_m=radius, target_turn_deg=target))
            (output / f"{stem}.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/outputs/invite_direction_cases")
    parser.add_argument("--checkpoint", type=Path, default=Path("motion_models/outputs/invite_direction_v1/checkpoint.pt"))
    args = parser.parse_args()
    prepare(args.output.resolve(), args.checkpoint)
