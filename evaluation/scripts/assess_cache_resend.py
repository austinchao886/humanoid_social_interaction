"""Audit native heading resets and measure torso-to-visitor error in paired left yields."""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.scripts.assess_pelvis_yaw import CHECKPOINT, read, trial_dir, wrap

MODES = ("resend", "fresh")
LABELS = ("Resend cached motion", "New plans only")
HEADERS = re.compile(
    r"\[StreamedMotionMerger\] Processing (\d+) frames, incoming_frame_start=(\d+), frame_step=1"
)
MARKERS = {
    "catchup": "did_catchup=1",
    "forced": "forcing catch-up",
    "heading_reset": "Reset heading state to ",
    "reference_reset": "Reset init reference data root rotation to current frame:",
    "delta_reset": "Reset delta heading to 0",
}


def audit_native(trial, trace, packet_csv):
    log = (trial / "sonic.log").read_text(errors="replace")
    headers = list(HEADERS.finditer(log))
    start = trace["first_tick"] + 175  # Stream numbering includes the standing warmup.
    indices = [i for i, m in enumerate(headers) if int(m[2]) == start[0]]
    assert len(indices) == 1
    first = indices[0]
    active = headers[first:]
    np.testing.assert_array_equal([int(m[2]) for m in active], start)
    np.testing.assert_array_equal([int(m[1]) for m in active], trace["length"])
    before = log[: active[0].start()]
    setup = {key: before.count(marker) for key, marker in MARKERS.items()}

    decisions = set(trace["decision_tick"])
    previous_end = None
    rows = []
    for i, header in enumerate(active):
        end = active[i + 1].start() if i + 1 < len(active) else len(log)
        block = log[header.end() : end]
        tick = int(trace["publish_tick"][i])
        frame_end = int(header[2]) + int(header[1]) - 1
        row = dict(
            tick=tick,
            time_s=tick / 50,
            cached=tick not in decisions,
            first_frame=int(header[2]),
            last_frame=frame_end,
            same_end=frame_end == previous_end,
        )
        row.update({key: block.count(marker) for key, marker in MARKERS.items()})
        if row["forced"]:
            logged = re.findall(
                r"incoming_frame_end \((\d+)\) <= stream_window_end \((\d+)\)", block
            )
            assert logged == [(str(frame_end), str(previous_end))]
        rows.append(row)
        previous_end = frame_end
    with packet_csv.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for csv_name, col, expected in (
        ("motion_name", "motion_name", "streamed"),
        ("motion_playing", "playing_0", "1.000000000"),
    ):
        with (trial / "controller" / f"{csv_name}.csv").open() as stream:
            lookup = {int(r["index"]): r[col] for r in csv.DictReader(stream)}
        assert all(lookup.get(int(i)) == expected for i in trace["native_index"])
    counts = {key: sum(r[key] for r in rows) for key in MARKERS}
    counts.update(
        publications=len(rows),
        cached=sum(r["cached"] for r in rows),
        same_end=sum(r["same_end"] for r in rows),
        cached_heading_resets=sum(r["heading_reset"] for r in rows if r["cached"]),
        matched_native_samples=len(trace["native_index"]),
        before_skill=setup,
    )
    return counts


def measure(out, start, repeat, ax):
    settings = []
    plans = []
    forecasts = []
    forks = []
    curves = []
    reports = []
    for mode, label, color in zip(MODES, LABELS, ("#3464ac", "#b14919")):
        trial = trial_dir(out, mode, start, repeat)
        base = f"{mode}_{start}_{repeat}"
        meta = read(trial / "trial.json")
        cfg = meta["settings"].copy()
        assert cfg.pop("resend_cached_window") is (mode == "resend")
        assert cfg["pelvis_yaw_study"] == "model" and cfg["replan_ticks"] == 20
        assert cfg["paired_start"]["fork_tick"] == 0 and cfg["pilot"]["route_id"] == "pass_left"
        assert meta["checkpoint_sha256"] == CHECKPOINT and meta["samples"] == 825
        settings.append(cfg)
        forks.append(read(trial / "fork.json"))
        with np.load(trial / "fork_plan.npz") as z:
            plans.append(dict(z))
        with np.load(trial / "yaw_trace.npz") as z:
            np.testing.assert_array_equal(z["decision_tick"], np.arange(0, 825, 20))
            np.testing.assert_array_equal(
                z["publish_tick"], np.arange(0, 825, 10 if mode == "resend" else 20)
            )
            np.testing.assert_array_equal(np.diff(z["native_index"]), 1)
            assert len(z["native_index"]) == 825
            counts = audit_native(trial, z, out / f"{base}_packets.csv")
            forecasts.append(z["raw_yaw"][0])
        metrics = read(trial / "pilot_metrics.json")
        step = read(trial / "first_step.json")
        with np.load(trial / "pilot_trajectory.npz") as z:
            t = z["time_s"]
            assert len(t) == 3300 and np.isclose(t[0], 0) and np.isclose(t[-1], 16.495)
            delta = z["visitor_xy_yaw"][:, :2] - z["qpos"][:, :2]
            error = np.rad2deg(abs(wrap(np.arctan2(delta[:, 1], delta[:, 0]) - z["torso_yaw"])))
            moving = t >= cfg["pilot"]["walk_start_s"]
            np.testing.assert_allclose(
                [np.percentile(error[moving], 95), error[moving].max()],
                [metrics["facing_p95_deg"], metrics["max_facing_error_deg"]],
            )
            contact = np.flatnonzero(np.diff(np.r_[False, z["contact"], False].astype(int)))
            for begin, end in contact.reshape(-1, 2):
                ax.axvspan(t[begin], min(t[0] + end / 200, 16.5), color=color, alpha=0.09)
            curves.append((t, error))
            ax.plot(t, error, label=label, color=color, linewidth=1.6)
        reports.append(
            dict(
                mode=mode,
                trial=trial.name,
                geometry=start,
                repeat=repeat,
                prefix=cfg["paired_start"]["source"],
                fork_digest=forks[-1]["fork_digest"],
                native=counts,
                route=metrics,
                first_step=step,
            )
        )
    assert settings[0] == settings[1] and forks[0]["fork_digest"] == forks[1]["fork_digest"]
    assert plans[0].keys() == plans[1].keys()
    for key in plans[0]:
        np.testing.assert_array_equal(plans[0][key], plans[1][key])
    np.testing.assert_array_equal(forecasts[0], forecasts[1])
    np.testing.assert_allclose(curves[0][0], curves[1][0], atol=1e-8, rtol=0)
    np.savetxt(
        out / f"{start}_{repeat}_facing.csv",
        np.column_stack([curves[0][0], curves[0][1], curves[1][1]]),
        delimiter=",",
        header="time_s,resend_error_deg,fresh_error_deg",
        comments="",
        fmt="%.8f",
    )
    commands = np.array([f["lowcmd_q_rad"] for f in forks])
    return dict(
        geometry=start,
        repeat=repeat,
        initial_plan_identical=True,
        max_initial_native_command_difference_rad=float(abs(commands[0] - commands[1]).max()),
        runs=reports,
    )


def main(out):
    fig, grid = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    pairs = []
    for row, (start, geometry) in enumerate((("A", "0.99 m / +6°"), ("B", "1.02 m / −8°"))):
        for col, repeat in enumerate((1, 2)):
            ax = grid[row, col]
            pair = measure(out, start, repeat, ax)
            pairs.append(pair)
            ax.axhspan(0, 15, color="#449d77", alpha=0.11)
            ax.axhline(35, color="#62706d", linestyle="--", linewidth=0.8)
            ax.axvline(2.5, color="#858585", linestyle=":", linewidth=1)
            ax.set(title=f"Start {start}  ·  {geometry}  ·  repeat {repeat}", xlim=(0, 16.5))
            ax.grid(axis="y", alpha=0.2)
    grid[0, 0].set_ylim(bottom=0)
    fig.suptitle("G1 facing error during left yield", fontsize=18, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.932,
        "Measured torso to visitor bearing  |  Dotted line: visitor starts  |  Tinted bands: contact  |  P95 ≤15°, peak ≤35°",
        ha="center",
        fontsize=11,
    )
    fig.supxlabel("Time from skill start (s)")
    fig.supylabel("Absolute facing error (degrees)")
    fig.legend(
        *grid[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.913),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0.02, 0.025, 1, 0.86))
    fig.savefig(out / "facing_error.png", dpi=150)
    plt.close(fig)
    (out / "summary.json").write_text(
        json.dumps(dict(checkpoint_sha256=CHECKPOINT, pairs=pairs), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
