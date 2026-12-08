"""Compare measured approach trajectories in a standing-start and a switched trial."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.scripts.json_files import read_json
from evaluation.scripts.approach_scores import DISTANCE_BAND_M, MAX_FACING_DEG
from evaluation.scripts.approach_tracking import tracking_series


def plot_trials(standing, switched, output):
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.2), sharex="col", sharey="row", layout="constrained")
    try:
        for column, (folder, title) in enumerate(((standing, "From standing"), (switched, "After waving"))):
            segments = read_json(folder / "wrist_scores.json")["segments"]
            approach, = [s for s in segments if s["skill"] == "approach_visitor"]
            start, end = approach["window_s"]
            with np.load(folder / "footfall_trace.npz", allow_pickle=False) as trace:
                selected = ((trace["time_s"] >= start - 1e-8) & (trace["time_s"] < end - 1e-8)
                            & (trace["accepted_skill"] == "approach_visitor"))
                time, distance, error, _ = tracking_series(trace)[selected].T
                xy = trace["qpos"][selected, :2]
                direction = trace["visitor_xy_yaw"][selected, :2][0] - xy[0]
                displacement = (xy - xy[0]) @ (direction / np.linalg.norm(direction))
            for ax, values in zip(axes[:, column], (distance, displacement, error)):
                ax.plot(time - start, values, color="#005f73")
                for event in approach["footfalls"]["events"]:
                    if event["forward_m"] >= .03:
                        ax.axvline(event["time_s"], color="#bc582b", alpha=.5, lw=.9)
                ax.grid(alpha=.16)
            axes[0, column].axhspan(*DISTANCE_BAND_M, color="#91ba96", alpha=.3)
            axes[2, column].axhspan(-MAX_FACING_DEG, MAX_FACING_DEG, color="#91ba96", alpha=.3)
            axes[0, column].set_title(title)
            axes[2, column].set_xlabel("Time after approach command (s)")
        for ax, label in zip(axes[:, 0], ("Visitor distance (m)", "Pelvis advance (m)", "Torso facing error (°)")):
            ax.set_ylabel(label)
        fig.suptitle("Measured G1 motion  |  Vertical lines mark forward landings")
        fig.savefig(output, dpi=145)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standing", type=Path)
    parser.add_argument("switched", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_trials(args.standing, args.switched, args.output)

