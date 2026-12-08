"""Build the terminal-intervention selection from its verified parent and finished captures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from data_collection.scripts.validation.validate_dataset import sha256_file
from data_collection.scripts.validation.validate_selection import validate
from data_collection.scripts.verify_forward_intervention import verify
from evaluation.scripts.check_terminal_capture import audit
from motion_models.scripts.masked_flow import KNOTS
from motion_models.scripts.train_masked_flow import read_episodes


def first_settled_end(root, row, raw, record):
    meta = json.loads((root / row["metadata_path"]).read_text())
    origin = meta["provenance"]["parameters"]["first_physics_time_s"]
    with np.load(raw / "physics.npz") as trace:
        time = trace["time_s"]
        xy = trace["qpos"][:, :2]
        delta = trace["visitor_xy_yaw"][:, :2] - xy
        gap = np.linalg.norm(delta, axis=1)
        angle = np.arctan2(delta[:, 1], delta[:, 0]) - trace["torso_yaw"]
        facing = np.abs(np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle))))
        speed = np.zeros_like(time)
        speed[80:] = np.linalg.norm(xy[80:] - xy[:-80], axis=1) / 0.4
    with np.load(root / row["trajectory_path"]) as episode:
        frames = episode["time_s"]
    for end in frames[frames >= record["first_band_episode_s"] + 2.0]:
        last = np.searchsorted(time, origin + end + 1e-8, side="right") - 1
        if last < 400 or time[last - 400] < record["planner_s"]:
            continue
        block = slice(last - 400, last + 1)
        if (
            np.all(np.abs(gap[block] - 0.9) <= 0.05)
            and np.max(np.linalg.norm(xy[block] - xy[last - 400], axis=1)) <= 0.05
            and np.percentile(speed[block], 95) <= 0.06
            and np.percentile(facing[block], 95) <= 15
        ):
            anchors = np.arange(len(frames) - KNOTS[-1])
            keep = (anchors + KNOTS[0] >= record["first_teacher_frame"]) & (
                frames[anchors + KNOTS[-1]] <= end + 1e-7
            )
            windows = anchors[keep]
            if not len(windows):
                raise ValueError("No complete native target windows")
            record.update(
                expert_windows=len(windows),
                first_supervised_target_frame=int(windows[0] + KNOTS[0]),
                label_end_episode_s=float(end + 1e-7),
            )
            return record["label_end_episode_s"]
    raise ValueError(f"No aligned two-second hold in {raw}")


def prepare(bundle, name):
    root = Path("data_collection")
    parent = root / "data/datasets/approach_midrange_v1"
    dest = parent.parent / name
    config_path = Path("motion_models/config") / (name + ".yaml")
    if dest.exists() or config_path.exists():
        raise FileExistsError("Use a fresh selection and fit configuration name")
    checkpoint = Path("motion_models/outputs/approach_midrange_v1/final.pt")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    manifest = parent / "manifest.jsonl"
    if sha256_file(manifest) != state["masked_policy"]["dataset_sha256"]:
        raise ValueError(
            "Manifest differs from the step-1200 parent's training selection"
        )
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    spec = json.loads((parent / "dataset.json").read_text())
    cfg = yaml.safe_load(Path("motion_models/config/midrange_fit.yaml").read_text())
    cfg["dataset"] = name
    settings = cfg["training"]
    included, excluded = [], []
    for collection in sorted(
        (root / "data/processed/approach_visitor").glob("terminal_stall_*")
    ):
        row, record = verify(collection, root, checkpoint)
        raw = root / "data/raw/approach_visitor" / record["raw"]
        record.update(audit(raw, "execution_backend/sim/scenes/g1_visitor.xml"))
        if not record["admitted"]:
            excluded.append(record)
            continue
        end = first_settled_end(root, row, raw, record)
        settings["label_intervals_s"][collection.name] = [0, end]
        rows.append(row)
        spec["collection_contracts"][str(collection.relative_to(root))] = json.loads(
            (collection / "collection.json").read_text()
        )["contract"]
        included.append(record)
    if len(included) < 2:
        raise ValueError(
            "Fewer than two qualifying independent terminal demonstrations"
        )
    dest.mkdir()
    spec.update(dataset_id=name, episode_count=len(rows))
    (dest / "dataset.json").write_text(json.dumps(spec, indent=2) + "\n")
    selected = dest / "manifest.jsonl"
    selected.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = validate(dest, root, True)
    if report["status"] != "passed":
        raise ValueError(report)
    pools, _ = read_episodes(state, settings, state["masked_policy"]["masks"], selected)
    admission = dict(
        validation=report,
        corrections=included,
        excluded_finished=excluded,
        windows={key: len(value[0]) for key, value in pools.items()},
    )
    (bundle / "admission.json").write_text(json.dumps(admission, indent=2) + "\n")
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("Added", len(included), "terminal recordings.", admission["windows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Choose a simple new fit name")
    prepare(args.bundle, args.name)
