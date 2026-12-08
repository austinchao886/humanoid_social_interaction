"""Set the warmup pose of an experimental checkpoint from a training episode."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from motion_models.scripts.masked_flow import pelvis_angles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("collection")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(row) for row in args.manifest.read_text().splitlines()]
    (source,) = [
        row for row in rows if row["collection_id"] == args.collection and row["split"] == "train"
    ]
    episode = Path("data_collection") / source["trajectory_path"]
    if hashlib.sha256(episode.read_bytes()).hexdigest() != source["trajectory_sha256"]:
        raise ValueError("Training trajectory checksum differs from the manifest")
    state = torch.load(args.prior, map_location="cpu", weights_only=True)
    with np.load(episode, allow_pickle=False) as z:
        if z["joint_names"].tolist() != state["joint_names"] or z["time_s"][0] != 0:
            raise ValueError("Expected the initial frame of a compatible G1 episode")
        pose = np.r_[
            z["reference_joint_pos_rad"][0], pelvis_angles(z["reference_root_quat_wxyz"][0])
        ]
    state["initial_pose"][:31] = torch.as_tensor(pose[:31], dtype=state["initial_pose"].dtype)
    state["masked_policy"]["warmup_pose_source"] = {
        "trajectory_sha256": source["trajectory_sha256"],
        "frame": 0,
        "prior_sha256": hashlib.sha256(args.prior.read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        torch.save(state, output)


if __name__ == "__main__":
    main()
