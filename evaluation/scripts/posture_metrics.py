"""Classify measured arm postures and measure wave/beckon switch latency."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_collection"
READOUT_START = 5.


def posture_examples():
    examples = defaultdict(list)
    manifest = DATA / "data/datasets/wave_greet_beckon_recovery_v2/manifest.jsonl"
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        meta = json.loads((DATA / row["metadata_path"]).read_text())
        if len(meta["skill_schedule"]) != 1 or meta["provenance"]["parameters"]["source_metadata"]["recovery"] is not None:
            continue
        skill = meta["skill_schedule"][0]["skill_id"]
        with np.load(DATA / row["trajectory_path"], allow_pickle=False) as d:
            times = d["time_s"]
            region = (times >= READOUT_START) & (times < times[-1] - 2)
            examples[row["split"], skill].append(d["measured_joint_pos_rad"][region, 15:29])
    centers = {skill: np.concatenate(examples["train", skill]).mean(axis=0) for skill in ("wave_greet", "beckon")}
    midpoint = (centers["wave_greet"] + centers["beckon"]) / 2
    direction = centers["beckon"] - centers["wave_greet"]
    held_out = {}
    for skill in centers:
        rows = examples.get(("validation", skill)) or examples["val", skill]
        score = (np.concatenate(rows) - midpoint) @ direction
        held_out[skill] = float(np.mean((score > 0) == (skill == "beckon")))
    return midpoint, direction, held_out


def switch_latencies(data, midpoint, direction, timeline):
    times = data["time_s"]
    posture = ((data["joint_pos_rad"][:, 15:29] - midpoint) @ direction) > 0
    rows = []
    for idx, event in enumerate(timeline[1:], 1):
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
