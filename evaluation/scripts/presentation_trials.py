"""Create held-out reception geometries for checkpoint-only presentation trials."""
import argparse
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from common.scripts.workspace import WORKSPACE_ROOT as ROOT
from evaluation.scripts.poster_visit import RECEPTION_SCENE

CHECKPOINT = Path("motion_models/outputs/present_exhibit_v1/checkpoint.pt")
# Radius, unsigned angle from the stand normal, visitor lateral offset, presentation seconds.
CASES = {
    "middle": (1.75, 52.5, 0., 16.),
    "near": (1.85, 48., .45, 16.),
    "far": (2.10, 57., -.45, 16.),
    "show": (1.70, 55., .30, 3.06),
    "point": (1.95, 50., .60, 11.24),
}


def prepare_case(output, checkpoint, name, side):
    if side not in ("left", "right") or name not in CASES:
        raise ValueError("Unknown presentation station")
    radius, angle, lateral, seconds = CASES[name]
    sign = -1 if side == "left" else 1
    tree = ET.parse(ROOT / RECEPTION_SCENE)
    scene = tree.getroot()
    world = scene.find("worldbody")
    stand = list(map(float, world.find("geom[@name='stand_base']").get("pos").split()))
    target = list(map(float, world.find("site[@name='poster_target']").get("pos").split()))
    x = stand[0] + radius * math.cos(math.radians(angle))
    y = stand[1] + sign * radius * math.sin(math.radians(angle))
    visitor = (stand[0] + 2.5, stand[1] + sign * lateral)
    poster_angle = math.atan2(target[1] - y, target[0] - x)
    human_angle = math.atan2(visitor[1] - y, visitor[0] - x)
    yaw = math.atan2(math.sin(poster_angle) + math.sin(human_angle),
                     math.cos(poster_angle) + math.cos(human_angle))

    def local(u, v):
        return [(u - x) * math.cos(yaw) + (v - y) * math.sin(yaw),
                (v - y) * math.cos(yaw) - (u - x) * math.sin(yaw)]

    # Simulation starts at (0, 0) facing +X. Keep the entire room rigid in that frame.
    include = scene.find("include")
    original = (ROOT / RECEPTION_SCENE).parent / include.get("file")
    include.set("file", os.path.relpath(original, output))
    meshes = ROOT / "third_party/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/meshes"
    scene.insert(1, ET.Element("compiler", meshdir=os.path.relpath(meshes, output)))
    room = ET.Element("body", name="reception_world", pos="{} {} 0".format(*local(0, 0)),
                      quat=f"{math.cos(yaw / 2)} 0 0 {-math.sin(yaw / 2)}")
    for child in list(world):
        world.remove(child)
        room.append(child)
    world.append(room)
    path = output / f"{side}_{name}.xml"
    tree.write(path, encoding="unicode")
    face = math.atan2(target[1] - visitor[1], target[0] - visitor[0])
    settings = dict(
        checkpoint=str(checkpoint), standing_hand_policy=True, capture_only=True, record_footfalls=True,
        scene=str(path.relative_to(ROOT)), duration_s=round(6.4 + seconds, 2),
        skills=[dict(time_s=0., skill="wait_neutral"), dict(time_s=2.4, skill="present_exhibit"),
                dict(time_s=round(2.4 + seconds, 2), skill="wait_neutral")],
        visitor=dict(position_xy_m=local(*visitor), yaw_keyframes_deg=[[0., math.degrees(face - yaw)]]),
        station=dict(side=side, radius_m=radius, angle_deg=angle, origin_xy_m=[x, y],
                     heading_deg=math.degrees(yaw), visitor_xy_m=list(visitor)))
    path.with_suffix(".yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    return settings


def prepare(output, checkpoint=CHECKPOINT):
    output.mkdir(exist_ok=True, parents=True)
    for side in ("left", "right"):
        for name in CASES:
            prepare_case(output, checkpoint, name, side)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/outputs/presentation_trials")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    prepare(args.output.resolve(), args.checkpoint)
