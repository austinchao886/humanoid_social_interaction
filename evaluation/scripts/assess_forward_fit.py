"""Compare independent standing-start MuJoCo trials and the measured native demonstration."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.scripts.assess_daily_approach import trial_for
from evaluation.scripts.assess_cache_resend import audit_native
from evaluation.scripts.run_daily_approach import settings
from motion_models.scripts.masked_flow import wrap


VARIANTS = {
    "baseline": ("Original", "motion_models/outputs/approach_native_round1/final.pt"),
    "flow_best": (
        "Fit · validation",
        "motion_models/outputs/approach_forward_fit_v1/checkpoint.pt",
    ),
    "flow_final": ("Fit · 1800 steps", "motion_models/outputs/approach_forward_fit_v1/final.pt"),
    "posture_prior": (
        "Demo stance · original",
        "motion_models/outputs/approach_forward_standing/prior.pt",
    ),
    "posture_fit": ("Demo stance · fit", "motion_models/outputs/approach_forward_standing/fit.pt"),
    "slow_best": (
        "Slow-start fit · validation",
        "motion_models/outputs/approach_forward_slow_start/checkpoint.pt",
    ),
    "slow_final": (
        "Slow-start fit · 1800 steps",
        "motion_models/outputs/approach_forward_slow_start/final.pt",
    ),
}


def score(directory, expected, checkpoint, label, repeat, out):
    trial = json.loads((directory / "trial.json").read_text())
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if trial["checkpoint_sha256"] != digest or trial["settings"] != expected:
        raise ValueError(f"Trial settings or checkpoint changed in {directory}")
    with np.load(directory / "pilot_trajectory.npz") as traces:
        t = traces["time_s"]
        robot_xy = traces["qpos"][:, :2]
        visitor_xy = traces["visitor_xy_yaw"][:, :2]
        np.testing.assert_allclose(
            visitor_xy, np.broadcast_to(visitor_xy[0], visitor_xy.shape), atol=1e-7
        )
        delta = visitor_xy - robot_xy
        distance = np.linalg.norm(delta, axis=1)
        facing = np.abs(
            np.rad2deg(wrap(np.arctan2(delta[:, 1], delta[:, 0]) - traces["torso_yaw"]))
        )
        contacts = int(traces["contact"].sum())
    np.testing.assert_allclose(t, np.arange(3200) / 200, atol=1e-7, rtol=0)
    in_band = (distance >= 0.8) & (distance <= 1.0)
    scored = t >= 7
    final = t >= t[-1] - 2
    fraction = float(in_band[scored].mean())
    p95 = float(np.percentile(facing[scored], 95))
    metrics = json.loads((directory / "pilot_metrics.json").read_text())
    np.testing.assert_allclose(
        [distance[-1], distance.min(), fraction, p95, contacts],
        [
            metrics["final_distance_m"],
            metrics["min_distance_m"],
            metrics["tracking_in_band_fraction"],
            metrics["facing_p95_deg"],
            metrics["contact_samples"],
        ],
    )
    with np.load(directory / "yaw_trace.npz") as trace:
        np.testing.assert_array_equal(trace["decision_tick"], np.arange(0, 800, 20))
        np.testing.assert_array_equal(trace["publish_tick"], np.arange(0, 800, 10))
        audit = audit_native(directory, trace, out / f"{label}_{repeat}_packets.csv")
        if audit["kept_suffix"] != 40 or audit["heading_reset"] or audit["frame_zero_anchor"]:
            raise ValueError("The native receiver did not preserve the cached heading")
    if metrics["checks"]["final"] != bool(in_band[final].all()):
        raise ValueError("Final two-second score differs from raw trajectory")
    row = dict(
        variant=label,
        repeat=repeat,
        trial=directory.name,
        checkpoint=checkpoint,
        sha256=digest,
        final_m=float(distance[-1]),
        minimum_m=float(distance.min()),
        first_in_band_s=float(t[in_band][0]) if np.any(in_band) else None,
        in_band_pct=100 * fraction,
        facing_p95_deg=p95,
        contact_samples=contacts,
        checks=metrics["checks"],
        passed=metrics["behavior_passed"],
        cached_kept=audit["kept_suffix"],
        heading_resets=audit["heading_reset"],
    )
    return row, (t, distance, facing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("baseline_bundle", type=Path)
    args = parser.parse_args()
    out = args.output
    records = []
    curves = {}
    for label, (_, checkpoint) in VARIANTS.items():
        for repeat in (1, 2):
            prefix = f"static_front_{repeat}"
            expected = settings("static_front")
            if label == "baseline":
                bundle = args.baseline_bundle
            else:
                expected.update(checkpoint=checkpoint, record_motion_signals=True)
                bundle = out
                prefix = f"{label}_{prefix}"
            directory = trial_for(bundle, prefix)
            row, series = score(directory, expected, checkpoint, label, repeat, out)
            records.append(row)
            curves[label, repeat] = series
    (out / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
    with (out / "traces.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "repeat", "time_s", "measured_distance_m", "facing_error_deg"])
        for (label, repeat), series in curves.items():
            writer.writerows((label, repeat, *point) for point in zip(*series))
    manifest = Path("data_collection/data/datasets/approach_forward_v1/manifest.jsonl")
    (source,) = [
        r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["collection_id"] == "approach_visitor_v1"
    ]
    trajectory = Path("data_collection") / source["trajectory_path"]
    if hashlib.sha256(trajectory.read_bytes()).hexdigest() != source["trajectory_sha256"]:
        raise ValueError("Demonstration checksum mismatch")
    with np.load(trajectory) as episode:
        teacher_t = episode["time_s"]
        teacher_gap = np.linalg.norm(
            episode["measured_root_position_m"][:, :2] - episode["visitor_position_xy_m"][:, 0],
            axis=1,
        )
    before_turn = teacher_t < 10
    fig, axes = plt.subplots(
        2, len(VARIANTS), figsize=(17, 5.2), sharex=True, sharey="row", layout="constrained"
    )
    for i, (key, (title, _)) in enumerate(VARIANTS.items()):
        distance_ax, facing_ax = axes[:, i]
        distance_ax.plot(
            teacher_t[before_turn],
            teacher_gap[before_turn],
            color="#42694f",
            ls="--",
            lw=1.1,
            label="Teacher demo",
        )
        distance_ax.set_title(title, fontsize=9)
        distance_ax.axhspan(0.8, 1.0, color="#84b98f", alpha=0.34)
        distance_ax.set_ylim(0.65, 2.25)
        facing_ax.axhspan(0, 15, color="#84b98f", alpha=0.34)
        for axis in (distance_ax, facing_ax):
            axis.axvline(7, linestyle=":", color="0.4", lw=0.8)
            axis.grid(axis="y", alpha=0.2)
            axis.set_xlim(0, 16)
        for repeat, color in [(1, "#176a89"), (2, "#bc571a")]:
            t, distance, facing = curves[key, repeat]
            distance_ax.plot(t, distance, color=color, lw=1.3, label=f"Repeat {repeat}")
            facing_ax.plot(t, facing, color=color, lw=1.0)
    axes[1, 0].set_ylim(0, max(series[2].max() for series in curves.values()) * 1.05)
    axes[0, 0].set_ylabel("Distance (m)")
    axes[1, 0].set_ylabel("Facing error (deg)")
    axes[0, 0].legend(loc="center", fontsize=8, frameon=False)
    fig.supxlabel("Time from skill start (s)")
    fig.suptitle("G1 approaches a stationary visitor from 2 m  |  green bands show the targets")
    fig.savefig(out / "distance_facing.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
