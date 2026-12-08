"""Plot measured trajectories for both policies and both visitor behaviors."""

import sys
from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluation.scripts.assess_daily_approach import trial_for

def main(bundle):
    new = bundle.parent / "approach_ranges_v1_heldout"
    old = bundle / "baseline"
    design = json.loads((old / "design.json").read_text())
    fig, axes = plt.subplots(
        4, 4, figsize=(13, 8.8), sharex="col", sharey="row", layout="constrained"
    )
    for case in design["cases"]:
        label = case["label"]
        column = int(label[-1])
        row = 0 if case["motion"] == "static" else 2
        for directory, color, name in (
            (old, "#77767c", "Step 1200"),
            (new, "#086f86", "Range fit"),
        ):
            samples = np.loadtxt(
                directory / (label + "_trace.csv"), delimiter=",", skiprows=1
            )
            axes[row, column].plot(
                samples[:, 0], samples[:, 1], c=color, lw=1.4, label=name
            )
            axes[row + 1, column].plot(samples[:, 0], abs(samples[:, 2]), c=color, lw=1.25)
        for ax, lo, hi in ((axes[row, column], 0.8, 1.0), (axes[row + 1, column], 0, 15)):
            ax.axhspan(lo, hi, color="#b5d8b9", alpha=0.65, zorder=0)
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xlim(0, case["seconds"])
        axes[0, column].set_title(f"Start at {case['distance_m']:.2f} m")
    for ax, text in zip(
        axes[:, 0],
        (
            "Stationary visitor\nDistance (m)",
            "Torso error (deg)",
            "Incoming visitor\nDistance (m)",
            "Torso error (deg)",
        ),
    ):
        ax.set_ylabel(text)
    for row in axes:
        peak = max(line.get_ydata().max() for ax in row for line in ax.lines)
        row[0].set_ylim(0, max(1.1, peak * 1.05))
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Autonomous approach at held-out starting distances")
    fig.supxlabel("Time since skill start (s)")
    fig.savefig(bundle / "comparison.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
