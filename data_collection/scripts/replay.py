"""Replay a validated G1 episode through the running SONIC simulation controller."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from execution_backend.sim.scripts.python_env import use_sonic_python

if __name__ == "__main__":
    use_sonic_python("data_collection.scripts.replay")

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import zmq

from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT, DATASET_CONTRACT_PATH
from data_collection.scripts.validation import validate_dataset
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ, open_reference_stream, send_reference

# The release encoder observes 10 frames spaced five policy ticks apart.
LOOKAHEAD = (10 - 1) * 5 + 1
STRIDE = 8
WINDOW = LOOKAHEAD + 2 * STRIDE


@dataclass
class Episode:
    source: str
    times: np.ndarray
    joint_names: tuple
    positions: np.ndarray
    velocities: np.ndarray
    quaternions: np.ndarray


def load_episode(collection, episode_id, source=None):
    report = validate_dataset.validate(collection, DATASET_CONTRACT_PATH, DATA_COLLECTION_ROOT / "data/skills.json")
    if report["status"] != "passed":
        errors = list(report["errors"])
        for entry in report["episodes"]:
            errors.extend(f"{entry['episode_id']}: {error}" for error in entry["errors"])
        raise ValueError("Collection failed validation: " + "; ".join(errors))

    kind = validate_dataset.read_json(collection / "collection.json")["record_type"]
    if source is None:
        if kind == "paired":
            raise ValueError("Choose --source measured or reference for a paired episode")
        source = kind
    if source not in ("measured", "reference") or kind not in (source, "paired"):
        raise ValueError(f"The {kind} collection does not provide {source} trajectories")
    with (collection / "manifest.jsonl").open() as manifest:
        rows = (json.loads(line) for line in manifest if line.strip())
        row = next((item for item in rows if item["episode_id"] == episode_id), None)
    if row is None:
        raise ValueError(f"Episode {episode_id!r} is absent from the manifest")

    meta = validate_dataset.read_json(validate_dataset.resolve_contained_path(collection, row["metadata_path"]))
    position = f"{source}_joint_pos_rad"
    velocity = f"{source}_joint_vel_rad_s"
    rotation = f"{source}_root_quat_wxyz"
    if meta["frames"].get(rotation, {}).get("frame_id") != "world":
        raise ValueError(f"Replay requires a world-frame pelvis orientation ({rotation})")
    path = validate_dataset.resolve_contained_path(collection, row["trajectory_path"])
    with np.load(path, allow_pickle=False) as data:
        for name in (position, velocity, rotation):
            if name not in data:
                raise ValueError(f"Missing required replay channel: {name}")
            if f"{name}_valid" in data and not np.all(data[f"{name}_valid"]):
                raise ValueError(f"Replay channel has missing samples: {name}")
        return Episode(source, data["time_s"], tuple(data["joint_names"]),
                       data[position], data[velocity], data[rotation])


def resample_episode(episode):
    """Sample the physical time axis on SONIC's clock and retain the final sample."""
    times = episode.times - episode.times[0]
    last_tick = math.ceil(times[-1] * CONTROL_HZ - 1e-8)
    targets = np.minimum(np.arange(last_tick + 1) / CONTROL_HZ, times[-1])
    targets[-1] = times[-1]

    def linear(values):
        return np.column_stack([np.interp(targets, times, column) for column in values.T])

    rotations = Rotation.from_quat(np.roll(episode.quaternions, -1, axis=1))
    xyzw = Slerp(times, rotations)(targets).as_quat()
    # q and -q denote the same pose. Keep the transmitted quaternion sequence continuous.
    switches = np.sum(xyzw[:-1] * xyzw[1:], axis=1) < 0
    signs = np.cumprod(np.where(switches, -1, 1))
    xyzw[1:] *= signs[:, None]
    return linear(episode.positions), linear(episode.velocities), np.roll(xyzw, 1, axis=1)


def replay(episode):
    positions, velocities, rotations = resample_episode(episode)
    count = len(positions)
    # A stationary tail supplies the encoder's future context for the last real frame.
    positions = np.pad(positions, ((0, LOOKAHEAD), (0, 0)), mode="edge")
    rotations = np.pad(rotations, ((0, LOOKAHEAD), (0, 0)), mode="edge")
    velocities = np.pad(velocities, ((0, LOOKAHEAD), (0, 0)))

    with open_reference_stream() as socket:
        start = time.monotonic()
        for first in range(0, len(positions), STRIDE):
            time.sleep(max(0, start + first / CONTROL_HZ - time.monotonic()))
            stop = min(first + WINDOW, len(positions))
            send_reference(socket, joint_names=episode.joint_names,
                           joint_pos_rad=positions[first:stop], joint_vel_rad_s=velocities[first:stop],
                           root_quat_wxyz=rotations[first:stop], first_frame=first)
            if stop == len(positions):
                break
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path, help="Processed collection directory")
    parser.add_argument("episode", help="Episode ID in manifest.jsonl")
    parser.add_argument("--source", choices=("measured", "reference"), help="Required for paired collections")
    args = parser.parse_args()
    try:
        episode = load_episode(args.collection, args.episode, args.source)
        print(f"{args.episode}: using {episode.source} as reference, {len(episode.times)} samples, "
              f"{episode.times[-1] - episode.times[0]:.3f} seconds. Waiting for a pose subscriber.", flush=True)
        count = replay(episode)
        print(f"Published {count} reference frames at {CONTROL_HZ} Hz plus {LOOKAHEAD} final hold frames.")
    except (KeyError, ValueError, OSError, zmq.ZMQError) as error:
        parser.exit(1, f"Replay failed: {error}\n")


if __name__ == "__main__":
    main()
