"""Read measured episodes from a dataset selection for callers outside Data Collection."""

from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT
from data_collection.scripts.validation.validate_dataset import resolve_contained_path


@dataclass(frozen=True)
class MeasuredEpisode:
    """One measured episode with joint columns identified by name."""

    episode_id: str
    split: str
    skill_id: str
    time_s: np.ndarray
    joint_names: tuple
    joint_pos_rad: np.ndarray


def is_recovery_episode(metadata):
    """Return whether an episode was generated as a recovery from a perturbed start."""
    source = metadata["provenance"]["parameters"]["source_metadata"]
    return source["recovery"] is not None


def read_measured_trajectory(trajectory_path):
    """Load timestamps, joint names and measured joint positions from one episode."""
    try:
        with np.load(trajectory_path, allow_pickle=False) as trajectory:
            time_s = trajectory["time_s"]
            joint_names = tuple(str(name) for name in trajectory["joint_names"])
            joint_pos_rad = trajectory["measured_joint_pos_rad"]
    except (OSError, EOFError, ValueError, KeyError, BadZipFile) as error:
        raise ValueError(f"{trajectory_path}: {error}") from error
    return time_s, joint_names, joint_pos_rad


def single_skill_measured_episodes(dataset_id, data_root=DATA_COLLECTION_ROOT):
    """Yield unmixed, non-recovery measured episodes of a dataset selection in manifest order."""
    data_root = Path(data_root)
    manifest = data_root / "data/datasets" / dataset_id / "manifest.jsonl"
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        metadata_path = resolve_contained_path(data_root, row["metadata_path"])
        metadata = json.loads(metadata_path.read_text())

        if len(metadata["skill_schedule"]) != 1:
            continue
        if is_recovery_episode(metadata):
            continue

        trajectory_path = resolve_contained_path(data_root, row["trajectory_path"])
        time_s, joint_names, joint_pos_rad = read_measured_trajectory(trajectory_path)
        yield MeasuredEpisode(
            episode_id=row.get("episode_id", trajectory_path.stem),
            split=row["split"],
            skill_id=metadata["skill_schedule"][0]["skill_id"],
            time_s=time_s,
            joint_names=joint_names,
            joint_pos_rad=joint_pos_rad,
        )
