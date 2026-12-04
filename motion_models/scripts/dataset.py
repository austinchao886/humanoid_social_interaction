"""Prepare normal episodes with paired observations and SONIC command targets."""

from collections import Counter
import json

import numpy as np
import torch

from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT
from data_collection.scripts.validation import validate_selection
from data_collection.scripts.validation.validate_dataset import resolve_contained_path, sha256_file
from motion_models.scripts.observations import model_inputs, observation_frames, wrap_angle


def command_sequence(times, schedule, skills):
    codes = np.full(len(times), -1, dtype=np.int64)
    for entry in schedule:
        active = (times >= entry["start_s"]) & (times < entry["end_s"])
        if (codes[active] >= 0).any():
            raise ValueError("Overlapping skill intervals")
        codes[active] = skills.index(entry["skill_id"])
    if (codes < 0).any():
        raise ValueError("Every observation must have an active skill")
    return codes


def episode_windows(data, reference, schedule, config):
    times = data["time_s"]
    if not np.allclose(np.diff(times), 0.02, rtol=0, atol=1e-6):
        raise ValueError("Expected 50 Hz decision times")
    if reference.shape != (len(times), 32) or not np.isfinite(reference).all():
        raise ValueError("Expected 29 joint and 3 pelvis angles per SONIC reference")
    if not np.allclose(reference[:, :29], data["reference_joint_pos_rad"], atol=1e-6, rtol=0):
        raise ValueError("SONIC targets disagree with the core reference")
    horizon = config["horizon_frames"]
    codes = command_sequence(times, schedule, config["skills"])
    # A window can begin on a new command, but must not anticipate a future switch.
    segments = np.cumsum(np.r_[True, np.diff(codes) != 0])
    changes = np.flatnonzero(np.diff(codes) != 0) + 1
    frames = np.union1d(np.arange(0, len(times) - horizon, config["sample_stride"]), changes)
    frames = frames[frames + horizon < len(times)]
    frames = frames[segments[frames] == segments[frames + horizon]]
    if not len(frames):
        raise ValueError("No windows for this episode and prediction horizon")
    visible = set().union(*(config["observation_masks"][skill] for skill in config["skills"]))
    features, anchor = observation_frames(data, visible)
    inputs = model_inputs(features, frames, codes[frames], config)
    future = frames[:, None] + np.arange(1, horizon + 1)
    delta = reference[future] - anchor[frames, None, :]
    delta[:, :, 29:] = wrap_angle(delta[:, :, 29:])
    return inputs, delta.astype(np.float32)


def load_splits(config):
    directory = DATA_COLLECTION_ROOT / "data/datasets" / config["dataset"]
    report = validate_selection.validate(directory, DATA_COLLECTION_ROOT, training=True)
    if report["status"] != "passed":
        raise ValueError(f"Dataset validation failed: {report['errors'][:1]} {report['training_blockers'][:1]}")
    manifest = directory / "manifest.jsonl"
    batches = {"train": [], "val": []}
    counts = {split: Counter() for split in batches}
    joint_names = None
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        split = row["split"]
        if split == "validation":
            split = "val"
        if split not in batches:
            continue
        meta_path = DATA_COLLECTION_ROOT / row["metadata_path"]
        meta = json.loads(meta_path.read_text())
        source = meta["provenance"]["parameters"]["source_metadata"]
        if source["recovery"] is not None:
            continue
        if meta["timing"]["alignment"] != "reference_at_t_measured_at_t":
            raise ValueError(f"Expected paired command-clock data in {meta_path}")
        sidecar = resolve_contained_path(meta_path.parent.parent, meta["annotations"]["path"])
        with np.load(DATA_COLLECTION_ROOT / row["trajectory_path"], allow_pickle=False) as data:
            names = data["joint_names"].tolist()
            if len(names) != 29 or len(set(names)) != 29 or (joint_names is not None and names != joint_names):
                raise ValueError(f"Unexpected joint order in {meta_path}")
            joint_names = names
            with np.load(sidecar, allow_pickle=False) as annotations:
                if not np.allclose(annotations["time_s"], data["time_s"], rtol=0, atol=1e-6):
                    raise ValueError(f"Target clock differs from observation clock in {meta_path}")
                pair = episode_windows(data, annotations["sonic_reference"], meta["skill_schedule"], config)
        batches[split].append(pair)
        mode = " -> ".join(entry["skill_id"] for entry in meta["skill_schedule"])
        counts[split][mode] += 1
    tensors = {}
    for split, pairs in batches.items():
        if not pairs:
            raise ValueError(f"No eligible {split} episodes")
        xs, ys = zip(*pairs)
        tensors[split] = (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)))
    return tensors, joint_names, counts, sha256_file(manifest)
