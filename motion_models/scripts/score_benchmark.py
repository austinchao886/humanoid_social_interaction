"""Summarize native physical gesture scores and measure handoff latency from arm postures."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from evaluation.scripts.posture_metrics import posture_examples, switch_latencies


def summarize(folder, midpoint, direction):
    metrics = json.loads((folder / "metrics.json").read_text())
    segments = metrics["segments"]
    for segment in segments:
        if "wave" in segment["intent"]:
            segment["accept"] = all(segment.get(key) for key in ("passed", "sweep_20cm_pass", "cycle_sweep_14cm_pass",
                "shoulder_90pct_pass", "frequency_target_15pct_pass")) and segment.get("complete_cycles", 0) >= 2
        else:
            segment["accept"] = bool(segment["passed"] and segment.get("complete_cycles", 0) >= 2)
    timeline = json.loads((folder / "intent_timeline.json").read_text())
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as d:
        delays = switch_latencies(d, midpoint, direction, timeline)
        t = d["time_s"]
        torso = np.rad2deg(np.unwrap(d["torso_yaw_rad"]))
        # Samples immediately before or after lateral visitor movement.
        headings = {str(sec): float(np.median(torso[(t >= sec-.3) & (t <= sec+.3)])) for sec in (11, 21, 35) if sec < t[-1]}
        visitor_turns = []
        if "-combined-" in folder.name:
            for start, end in [(5., 8.9), (9., 12.)]:
                ix = (t >= start) & (t < end)
                visitor_turns.append({"time_s": [start, end], "wave_sweep_cm": float(np.ptp(d["right_wrist_xyz_torso_m"][ix, 1]) * 100),
                                      "wrist_height_fraction": float(np.mean(d["right_wrist_height_above_shoulder_m"][ix] >= -.1))})
        vdir = np.arctan2(d["visitor_position_m"][:, 1] - d["root_pose_wxyz_m"][:, 1],
                          d["visitor_position_m"][:, 0] - d["root_pose_wxyz_m"][:, 0])
        initial_bearing = float(np.degrees(np.arctan2(np.sin(vdir[0] - d["torso_yaw_rad"][0]), np.cos(vdir[0] - d["torso_yaw_rad"][0]))))
    transport = json.loads((folder / "transport.json").read_text())
    handoffs = [dict(measured, **{k:v for k,v in original.items() if k in ("actual_max_joint_delta_rad", "reference_max_joint_delta_rad")})
                for measured, original in zip(delays, metrics["handoffs"])]
    return {"run": folder.name, "frames": metrics["frames"], "complete": metrics["complete"], "fell": metrics["fell"],
            "collision_samples": metrics["collision_samples"], "max_tilt_deg": metrics["max_root_tilt_deg"],
            "heading_mae_deg": metrics["heading_mae_deg"], "heading_p95_deg": metrics["heading_p95_deg"],
            "segments": segments, "handoffs": handoffs, "torso_yaw_deg_at_s": headings, "visitor_turn": visitor_turns,
            "initial_bearing_deg": initial_bearing, "packets": transport["pose_packets_forwarded"]}


def main(args):
    center, direction, held_out = posture_examples()
    runs = defaultdict(dict)
    if args.selection:
        names = json.loads(args.selection.read_text())
        folders = [args.runs / name for group in names.values() for name in group.values()]
    else:
        folders = sorted(args.runs.iterdir())
    for folder in folders:
        if not (folder / "transport.json").is_file() or not (folder / "metrics.json").is_file():
            continue
        policy, case, _ = folder.name.split("-", 2)
        if case in runs[policy]:
            raise ValueError(f"Multiple completed {policy}/{case} trials. Specify the run IDs with --selection.")
        runs[policy][case] = summarize(folder, center, direction)
    args.output.write_text(json.dumps({"posture_readout_validation_accuracy": held_out, "runs": runs}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--selection", type=Path, help="Optional JSON mapping from policy and case to run directory name")
    main(p.parse_args())
