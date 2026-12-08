"""Classify measured arm postures and measure wave/beckon switch latency."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_collection"
READOUT_START = 5.


def arm_samples(path):
    try:
        with np.load(path, allow_pickle=False) as trajectory:
            times = trajectory["time_s"]
            joints = trajectory["measured_joint_pos_rad"]
            if times.ndim != 1 or times.size == 0 or not np.isfinite(times).all():
                raise ValueError("expected finite trajectory timestamps")
            if joints.ndim != 2 or joints.shape[0] != times.size or joints.shape[1] < 29:
                raise ValueError("expected timestamps and at least 29 measured joint columns")
            region = (times >= READOUT_START) & (times < times[-1] - 2)
            samples = joints[region, 15:29]
            if not np.isfinite(samples).all():
                raise ValueError("non-finite measured arm positions")
            return samples
    except (OSError, EOFError, ValueError, KeyError, BadZipFile) as error:
        raise ValueError(f"{path}: {error}") from error


def posture_examples(data_root=DATA):
    examples = defaultdict(list)
    manifest = data_root / "data/datasets/wave_greet_beckon_recovery_v2/manifest.jsonl"
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        metadata = data_root / row["metadata_path"]
        meta = json.loads(metadata.read_text())
        if len(meta["skill_schedule"]) != 1 or meta["provenance"]["parameters"]["source_metadata"]["recovery"] is not None:
            continue
        skill = meta["skill_schedule"][0]["skill_id"]
        samples = arm_samples(data_root / row["trajectory_path"])
        if len(samples):
            examples[row["split"], skill].append(samples)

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
        if "approach_visitor" in (timeline[idx - 1]["intent"], event["intent"]):
            rows.append({"at_s": event["time_s"], "posture_latency_s": None, "status": "not_applicable"})
            continue
        if posture is None:
            posture = ((data["joint_pos_rad"][:, 15:29] - midpoint) @ direction) > 0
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
