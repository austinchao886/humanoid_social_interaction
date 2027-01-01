"""Classify measured arm postures and measure wave/beckon switch latency."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT
from data_collection.scripts.dataset_episodes import single_skill_measured_episodes
from evaluation.scripts.scenarios import WAVE_SKILLS

POSTURE_DATASET = "wave_greet_beckon_recovery_v2"
READOUT_START = 5.
ARM_JOINT_NAMES = tuple(
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                 "wrist_roll", "wrist_pitch", "wrist_yaw")
)


def arm_columns(joint_names):
    """Return the column of each arm joint, looked up by name."""
    names = [str(name) for name in joint_names]
    missing = [name for name in ARM_JOINT_NAMES if name not in names]
    if missing:
        raise ValueError("missing arm joints: " + ", ".join(missing))
    return [names.index(name) for name in ARM_JOINT_NAMES]


def arm_samples(episode):
    times = episode.time_s
    joints = episode.joint_pos_rad
    try:
        if times.ndim != 1 or times.size == 0 or not np.isfinite(times).all():
            raise ValueError("expected finite trajectory timestamps")
        if joints.ndim != 2 or joints.shape != (times.size, len(episode.joint_names)):
            raise ValueError("expected one measured joint position per timestamp and joint name")
        region = (times >= READOUT_START) & (times < times[-1] - 2)
        samples = joints[region][:, arm_columns(episode.joint_names)]
        if not np.isfinite(samples).all():
            raise ValueError("non-finite measured arm positions")
    except ValueError as error:
        raise ValueError(f"{episode.episode_id}: {error}") from error
    return samples


def posture_examples(data_root=DATA_COLLECTION_ROOT):
    examples = defaultdict(list)
    manifest = Path(data_root) / "data/datasets" / POSTURE_DATASET / "manifest.jsonl"
    for episode in single_skill_measured_episodes(POSTURE_DATASET, data_root):
        samples = arm_samples(episode)
        if len(samples):
            examples[episode.split, episode.skill_id].append(samples)

    centers = {}
    for skill in ("wave_greet", "beckon"):
        if not examples["train", skill]:
            raise ValueError(f"{manifest}: no usable training posture samples for {skill}")
        centers[skill] = np.concatenate(examples["train", skill]).mean(axis=0)
    midpoint = (centers["wave_greet"] + centers["beckon"]) / 2
    direction = centers["beckon"] - centers["wave_greet"]
    held_out = {}
    for skill in centers:
        rows = examples.get(("validation", skill)) or examples["val", skill]
        if not rows:
            raise ValueError(f"{manifest}: no usable validation posture samples for {skill}")
        score = (np.concatenate(rows) - midpoint) @ direction
        held_out[skill] = float(np.mean((score > 0) == (skill == "beckon")))
    return midpoint, direction, held_out


def switch_latencies(data, midpoint, direction, timeline):
    times = data["time_s"]
    posture = None
    rows = []
    for idx, event in enumerate(timeline[1:], 1):
        pair = (timeline[idx - 1]["intent"], event["intent"])
        if "approach_visitor" in pair or all(skill in WAVE_SKILLS for skill in pair):
            rows.append({"at_s": event["time_s"], "posture_latency_s": None, "status": "not_applicable"})
            continue
        if posture is None:
            arms = data["joint_pos_rad"][:, arm_columns(data["joint_names"])]
            posture = ((arms - midpoint) @ direction) > 0
        start = int(np.searchsorted(times, event["time_s"]))
        target = "beckon" in event["intent"]
        before = posture[max(0, start-25):start]
        next_switch = timeline[idx+1]["time_s"] if idx+1 < len(timeline) else float(times[-1])
        end = int(np.searchsorted(times, min(next_switch, event["time_s"] + 3)))
        delay = None
        if len(before) and np.mean(before != target) >= .8:
            for frame in range(start, end - 14):
                if np.all(posture[frame:frame+15] == target):
                    delay = float(times[frame] - times[start])
                    break
        rows.append({"at_s": event["time_s"], "posture_latency_s": delay})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the gesture scoring reference before simulation.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        midpoint, direction, accuracy = posture_examples()
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Gesture scoring data unavailable. Restore the wave_greet_beckon_recovery_v2 "
                       f"manifest and its processed episodes. {error}\n")
    np.savez(args.output, midpoint=midpoint, direction=direction, accuracy=json.dumps(accuracy))
    print("Gesture scoring reference ready.")
