"""Prepare exhibit-centered invitation cases for the scripted evaluator."""
import argparse
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from common.scripts.json_files import read_json
from common.scripts.workspace import WORKSPACE_ROOT as ROOT
from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT
from data_collection.scripts.validation.validate_dataset import sha256_file


EXPERIMENT = ROOT / "evaluation/experiments/invite_semicircle_v1"
TEMPLATE = ROOT / "evaluation/experiments/invite_rear_90_v1/rear.xml"


def target_turn_deg(angle, side, radius):
    if not 0 <= angle <= 90 or side not in ("left", "right") or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid semicircle geometry")
    return 90 - angle / 2


def geometry(angle, side, radius):
    """Translate from the local simulation origin to a fixed exhibit-centered world."""
    import numpy as np

    target = target_turn_deg(angle, side, radius)
    theta = np.deg2rad(angle if side == "right" else -angle)
    start = radius * np.array([np.cos(theta), np.sin(theta)])
    return start, target


def write_invite_scene(scene, nominal_start):
    xml = ET.parse(TEMPLATE)
    x, y = nominal_start
    xml.find(".//body[@name='invite_exhibit']").set("pos", f"{-x:.9f} {-y:.9f} 0")
    for element, attr in [(xml.find("include"), "file"), (xml.find("compiler"), "meshdir")]:
        original = TEMPLATE.parent / element.get(attr)
        element.set(attr, os.path.relpath(original, scene.parent))
    xml.write(scene, encoding="unicode")


def prepare(output, collection, recipe):
    from data_collection.scripts.invite_reference import compose

    output.relative_to(ROOT)
    case_ids = [item["id"] for item in recipe["cases"]]
    if (not case_ids or len(case_ids) != len(set(case_ids))
            or any(not name or Path(name).name != name or name in (".", "..") for name in case_ids)):
        raise ValueError("Each case needs a unique filename-safe ID")
    output.mkdir(parents=True, exist_ok=True)
    for item in recipe["cases"]:
        side = item["side"]
        source_id = item["source"]
        first = recipe["first_frame"][source_id]
        name = item["id"]
        start, target = geometry(item["angle_deg"], side, recipe["radius_m"])
        scene = output / (name + ".xml")
        write_invite_scene(scene, start)
        reference = output / (name + ".npz")
        compose(collection, scene, side, reference, target, source_episode=source_id, first_frame=first,
                yaw_trim_deg=item.get("yaw_trim_deg", 0), shoulder_trim_deg=item.get("shoulder_trim_deg", (0, 0)),
                shoulder_seed_deg=item.get("shoulder_seed_deg"))
        source = collection / "episodes" / (source_id + ".npz")
        metadata = read_json(source.with_suffix(".json"))
        settings = dict(
            demonstration_reference=str(reference.relative_to(ROOT)), turn_side=side,
            record_footfalls=True, scene=str(scene.relative_to(ROOT)), duration_s=7,
            skills=[dict(time_s=0, skill="invite_to_exhibit")],
            visitor=dict(position_xy_m=[0.9, 0], yaw_keyframes_deg=[[0, 180]]),
            invite_case=dict(**item, target_turn_deg=target, nominal_g1_xy_m=start.tolist(),
                             exhibit_xy_m=[0., 0.], source_group=metadata["group_id"], first_frame=first,
                             source_sha256=sha256_file(source), radius_m=recipe["radius_m"]),
        )
        (output / (name + ".yaml")).write_text(yaml.safe_dump(settings, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, default=DATA_COLLECTION_ROOT / "data/processed/multi_skill/turn_steps_teacher_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/outputs/invite_semicircle_v1")
    parser.add_argument("--recipe", type=Path, default=EXPERIMENT / "recipe.json")
    args = parser.parse_args()
    prepare(args.output.resolve(), args.collection, read_json(args.recipe))
