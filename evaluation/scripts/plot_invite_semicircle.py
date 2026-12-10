"""Plot sampled G1 positions and measured invite headings in exhibit coordinates."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from common.scripts.json_files import read_json


def draw(report, path):
    first = {}
    for trial in report["trials"]:
        if not trial["failures"]:
            first.setdefault(trial["case"]["id"], trial)
    if not first:
        raise ValueError("The report contains no accepted captures")
    groups = defaultdict(list)
    for trial in first.values():
        case = trial["case"]
        signed = case["angle_deg"] if case["side"] == "right" else -case["angle_deg"]
        groups[signed].append(trial)
    radius = next(iter(first.values()))["case"]["radius_m"]
    green, blue, ink = "#0f7769", "#1e58a5", "#1c303e"
    fig, (arc, angles) = plt.subplots(1, 2, figsize=(11, 5.3), gridspec_kw={"width_ratios": [1.23, 1]})
    fig.subplots_adjust(left=.055, right=.97, bottom=.22, top=.80, wspace=.29)
    fig.suptitle("Inviting from a semicircle around the exhibit", x=.055, y=.97,
                 ha="left", fontsize=19, color=ink, fontweight="bold")
    fig.text(.055, .891, f"{len(groups)} sampled G1 positions   /   {len(first)} admitted MuJoCo demonstrations",
             color="#405562", fontsize=11)
    polar = np.linspace(-np.pi / 2, np.pi / 2, 200)
    arc.plot(-radius*np.sin(polar), radius*np.cos(polar), color="#9eafba", lw=1.3)
    arc.plot(0, 0, "s", markersize=10, color="#d7832b")
    arc.text(0, -.13, "Exhibit", ha="center", fontsize=10, color=ink)
    for degree, trials in sorted(groups.items()):
        start = trials[0]["case"]["nominal_g1_xy_m"]
        x, y = -start[1], start[0]
        arc.scatter(x, y, s=36, color=ink, zorder=3)
        arc.text(1.19*x, 1.19*y + .035, f"{degree:+d}°" if degree else "0°",
                 ha="center", va="center", fontsize=9, color=ink)
        directions = {row["case"]["side"] for row in trials}
        for side in directions:
            headings = [row["metrics"]["turn_deg"] for row in trials if row["case"]["side"] == side]
            yaw = np.deg2rad(np.mean(headings))
            arc.annotate("", xy=(x-.17*np.sin(yaw), y+.17*np.cos(yaw)), xytext=(x, y),
                         arrowprops=dict(arrowstyle="-|>", color=green if side == "left" else blue, lw=1.8))
    arc.set(aspect="equal", xlim=(-1.55, 1.55), ylim=(-.28, 1.58))
    arc.axis("off")
    arc.set_title(f"G1 start position  ·  radius {radius:.2f} m", loc="left", fontsize=12, color=ink, pad=11)
    angles.plot([0,90], [90,45], ls="--", c="#80909a", lw=1.3, label="Target torso turn")
    for side, color in [("left", green), ("right", blue)]:
        rows = [r for r in first.values() if r["case"]["side"] == side]
        angles.scatter([r["case"]["angle_deg"] for r in rows], [abs(r["metrics"]["turn_deg"]) for r in rows],
                       s=37, marker="o" if side == "left" else "x", color=color, alpha=.85, zorder=3)
    angles.set_title("Executed torso rotation", loc="left", fontsize=12, color=ink, pad=10)
    angles.set(xlim=(-5,95), ylim=(38,98), xticks=range(0,91,15), yticks=[45,60,75,90],
               xlabel="Angle around exhibit, absolute (°)", ylabel="Torso turn from entry (°)")
    angles.grid(alpha=.17)
    angles.spines[["top","right"]].set_visible(False)
    fig.legend(handles=[Line2D([0],[0], marker="o", color=green, lw=0, label="Left turn"),
                        Line2D([0],[0], marker="x", color=blue, lw=0, label="Right turn"),
                        Line2D([0],[0], ls="--", color="#80909a", label="Target")],
               loc="lower center", bbox_to_anchor=(.5,.08), ncol=3, frameon=False)
    fig.text(.055,.045,"G1 initially faces up toward the visitor at 0.90 m. Arrows show the mean final torso heading relative to the initial heading.",
             fontsize=9, color="#405562")
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    draw(read_json(args.report), args.figure)
