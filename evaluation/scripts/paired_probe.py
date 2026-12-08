"""Replay a validated teacher target through the same simulated reference transport."""

import json
from pathlib import Path

import numpy as np

from data_collection.scripts.common.paths import DATASET_CONTRACT_PATH, DATA_COLLECTION_ROOT
from data_collection.scripts.replay import Episode, resample_episode
from data_collection.scripts.validation.validate_dataset import validate


class PairedProbe:
    def __init__(self, path, names, pilot):
        path = Path(path)
        collection = path.parent.parent
        report = validate(
            collection, DATASET_CONTRACT_PATH, DATA_COLLECTION_ROOT / "data/skills.json", True
        )
        metadata = json.loads(path.with_suffix(".json").read_text())
        manifest = [
            json.loads(line) for line in (collection / "manifest.jsonl").read_text().splitlines()
        ]
        if report["status"] != "passed" or not any(
            collection / r["trajectory_path"] == path for r in manifest
        ):
            raise ValueError("Probe requires an episode from a validated collection")
        if metadata["provenance"]["parameters"]["scenario"] != pilot:
            raise ValueError("Probe visitor route must match the recorded teacher route")
        with np.load(path, allow_pickle=False) as a:
            if list(names) != a["joint_names"].tolist():
                raise ValueError("Probe joint order mismatch")
            pos = a["reference_joint_pos_rad"]
            times = a["time_s"]
            vel = np.gradient(pos, times, axis=0)
            episode = Episode(
                "reference", times, tuple(names), pos, vel, a["reference_root_quat_wxyz"]
            )
            self.positions, self.velocities, self.rotations = resample_episode(episode)
        self.names = names

    def window(self, tick, warmup):
        if tick % 10:
            return None
        start = max(0, tick - 2)
        frames = np.arange(start, tick + 61)
        rows = np.minimum(frames, len(self.positions) - 1)
        velocities = self.velocities[rows].copy()
        velocities[frames >= len(self.positions)] = 0
        return dict(
            joint_names=self.names,
            joint_pos_rad=self.positions[rows],
            joint_vel_rad_s=velocities,
            root_quat_wxyz=self.rotations[rows],
            first_frame=warmup + start,
        )
