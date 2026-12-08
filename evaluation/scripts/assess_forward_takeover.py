"""Compare teacher takeover recordings with autonomous candidate rollouts on the same route."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.scripts.assess_forward_fit import score
from evaluation.scripts.assess_daily_approach import trial_for
from evaluation.scripts.run_daily_approach import settings
from evaluation.scripts.forward_landings import forward_landings
from motion_models.scripts.masked_flow import wrap

SCENE = "execution_backend/sim/scenes/g1_visitor.xml"
CHECKPOINTS = {
    "parent": "motion_models/outputs/approach_forward_slow_start/checkpoint.pt",
    "selected": "motion_models/outputs/approach_forward_takeover_v1/checkpoint.pt",
    "final": "motion_models/outputs/approach_forward_takeover_v1/final.pt",
}


def settled(trace):
    t = trace["time_s"]
    xy = trace["qpos"][:, :2]
    tail = t >= t[-1] - 2.0
    distance = np.linalg.norm(xy[tail] - trace["visitor_xy_yaw"][tail, :2], axis=1)
    earlier = np.column_stack([np.interp(t[tail] - 0.4, t, xy[:, i]) for i in (0, 1)])
    speed = float(np.percentile(np.linalg.norm(xy[tail] - earlier, axis=1) / 0.4, 95))
    drift = float(np.linalg.norm(xy[tail] - xy[tail][0], axis=1).max())
    return dict(
        final_drift_m=drift,
        final_speed_p95_m_s=speed,
        settled=bool(np.all(np.abs(distance - 0.9) <= 0.1) and drift <= 0.05 and speed <= 0.06),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("parent_bundle", type=Path)
    parser.add_argument("--midrange", action="store_true", help="Compare midrange interventions with their step-400 parent")
    args = parser.parse_args()
    out = args.bundle
    sources = json.loads((out / "admission.json").read_text())["corrections"]
    records = []
    series = {}
    for entry in sources:
        raw = Path("data_collection/data/raw/approach_visitor") / entry["raw"]
        with np.load(raw / "physics.npz") as z:
            t = z["time_s"]
            delta = z["visitor_xy_yaw"][:, :2] - z["qpos"][:, :2]
            error = np.abs(np.rad2deg(wrap(np.arctan2(delta[:, 1], delta[:, 0]) - z["torso_yaw"])))
            row = dict(
                variant="teacher",
                trial=entry["raw"],
                switch_s=entry["planner_s"],
                final_m=float(np.linalg.norm(delta[-1])),
                **settled(z),
                **forward_landings(z, SCENE),
            )
            series["teacher", row["trial"]] = t, np.linalg.norm(delta, axis=1), error, row
            records.append(row)
    checkpoints = CHECKPOINTS
    if args.midrange:
        folder = "motion_models/outputs/approach_midrange_v1"
        checkpoints = dict(parent=CHECKPOINTS["selected"], selected=f"{folder}/checkpoint.pt", final=f"{folder}/final.pt")
    for mode, checkpoint in checkpoints.items():
        bundle = args.parent_bundle if mode == "parent" else out
        prefix = ("selected" if args.midrange else "slow_best") if mode == "parent" else mode
        repeats = (1, 2) if mode == "parent" and not args.midrange else (1, 2, 3, 4)
        for repeat in repeats:
            label = prefix if repeat <= 2 else prefix + "_confirm"
            trial = trial_for(bundle, f"{label}_static_front_{1+(repeat-1)%2}")
            cfg = settings("static_front")
            cfg.update(checkpoint=checkpoint, record_motion_signals=True)
            row, (t, dist, yaw) = score(trial, cfg, checkpoint, mode, repeat, out)
            with np.load(trial / "pilot_trajectory.npz") as z:
                row.update(settled(z), **forward_landings(z, SCENE))
            row["goal_passed"] = bool(
                row["passed"] and row["settled"] and row["longest_alternating_steps"] >= 3
            )
            if args.midrange:
                hits = np.flatnonzero(dist < 1.4)
                row["first_below_handoff_range_s"] = float(t[hits[0]]) if len(hits) else None
                row["goal_passed"] = bool(row["passed"] and row["settled"])
            records.append(row)
            series[mode, str(repeat)] = t, dist, yaw, row
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey="row", layout="constrained")
    titles = [
        "Learner → Native Teacher",
        "Parent candidate",
        "Fine-tuned · validation",
        "Fine-tuned · final",
    ]
    colors = ["#146887", "#b65430", "#557b46", "#765487", "#675b38", "#a34d73"]
    for i, (mode, title) in enumerate(zip(("teacher", *CHECKPOINTS), titles)):
        top, bottom = axes[:, i]
        top.set_title(title)
        top.axhspan(0.8, 1, color="#92b995", alpha=0.3)
        top.axhline(0.9, color="#4d7753", ls="--", lw=0.8)
        bottom.axhspan(0, 15, color="#92b995", alpha=0.3)
        pair = [value for (name, _), value in series.items() if name == mode]
        for j, (t, d, a, row) in enumerate(pair):
            color = colors[j % len(colors)]
            for ax, values in ((top, d), (bottom, a)):
                ax.plot(t, values, lw=1.25, color=color, label=f"Run {j+1}")
                if mode == "teacher":
                    ax.scatter(
                        row["switch_s"],
                        np.interp(row["switch_s"], t, values),
                        s=24,
                        color=color,
                        zorder=4,
                    )
                else:
                    ax.axvline(7, color="0.5", ls=":", lw=0.55)
            for event in row["events"]:
                if event["streak"] in (2, 3):
                    top.plot(
                        event["time_s"],
                        np.interp(event["time_s"], t, d),
                        "|" if event["streak"] == 2 else "+",
                        color=color,
                        ms=9,
                    )
        top.legend(fontsize=8, frameon=False)
        for ax in top, bottom:
            ax.grid(axis="y", alpha=0.18)
            ax.set_xlim(0, 16)
    axes[0, 0].set_ylabel("Measured distance (m)")
    axes[1, 0].set_ylabel("Facing error (deg)")
    axes[1, 0].set_ylim(bottom=0)
    fig.suptitle(
        "Forward approach from 2 m   •   dots mark Teacher takeover; | and + mark steps 2 and 3",
        fontsize=14,
    )
    fig.supxlabel("Seconds after skill start")
    fig.savefig(out / "distance_facing.png", dpi=155)
    plt.close(fig)
    (out / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
    with (out / "traces.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "run", "time_s", "distance_m", "facing_error_deg"])
        for (label, run), (t, d, a, _) in series.items():
            writer.writerows((label, run, *sample) for sample in zip(t, d, a))


if __name__ == "__main__":
    main()
