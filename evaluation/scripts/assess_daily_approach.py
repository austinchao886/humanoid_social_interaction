"""Assess measured distance, visitor facing and independent robot travel on everyday encounters."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.scripts.assess_cache_resend import audit_native
from evaluation.scripts.assess_pelvis_yaw import CHECKPOINT, read, wrap
from evaluation.scripts.run_daily_approach import CASES, settings

TITLES = (
    "Stationary · 2.0 m, 0°",
    "Stationary · 1.8 m, −43°",
    "Both approach · 2.0 m, 0°",
    "Both approach · 1.8 m, −43°",
    "Hold · 0.9 m, +14°",
    "Visitor walks away · 0.9 m, +14°",
)


def trial_for(out, label):
    line = (out / f"{label}.log").read_text().splitlines()[0]
    if not line.startswith("Trial output: "):
        raise ValueError(f"No evaluation output in {label}")
    return out.parent / Path(line.split(": ", 1)[1]).name


def radial_travel(t, robot, visitor):
    # 0.1 s bins include five 50 Hz visitor updates; use the midpoint line of sight.
    index = np.arange(0, len(t), 20)
    offset = visitor[index] - robot[index]
    los = offset[:-1] + offset[1:]
    los /= np.linalg.norm(los, axis=1, keepdims=True)
    robot_step = (np.diff(robot[index], axis=0) * los).sum(axis=1)
    visitor_step = -(np.diff(visitor[index], axis=0) * los).sum(axis=1)
    return (t[index][:-1] + t[index][1:]) / 2, robot_step, visitor_step


def measure(out, case, repeat):
    label = f"{case}_{repeat}"
    trial = trial_for(out, label)
    meta = read(trial / "trial.json")
    cfg = meta["settings"]
    assert cfg == settings(case) and meta["checkpoint_sha256"] == CHECKPOINT
    pilot = cfg["pilot"]
    mutual = case.startswith("mutual")
    near = pilot["initial_distance_m"] <= 1
    ticks = np.arange(round(pilot["duration_s"] * 50))
    assert meta["samples"] == len(ticks)
    with np.load(trial / "yaw_trace.npz") as z:
        np.testing.assert_array_equal(z["decision_tick"], ticks[::20])
        np.testing.assert_array_equal(z["publish_tick"], ticks[::10])
        native = audit_native(trial, z, out / f"{label}_packets.csv")
    assert native["kept_suffix"] == len(ticks[10::20])
    assert native["heading_reset"] == native["frame_zero_anchor"] == 0
    with np.load(trial / "pilot_trajectory.npz") as z:
        t = z["time_s"]
        robot = z["qpos"][:, :2]
        visitor = z["visitor_xy_yaw"][:, :2]
        torso = z["torso_yaw"]
        contact = z["contact"]
        height = z["qpos"][:, 2]
    np.testing.assert_allclose(t, np.arange(len(ticks) * 4) / 200, rtol=0, atol=1e-7)
    offset = visitor - robot
    distance = np.linalg.norm(offset, axis=1)
    error = np.rad2deg(np.abs(wrap(np.arctan2(offset[:, 1], offset[:, 0]) - torso)))
    band = np.abs(distance - pilot["desired_distance_m"]) <= 0.1
    # The ordinary far pilot gives 7 s to approach, including on the early-moving routes.
    start = pilot["walk_start_s"] if near else 7.0
    tracking = t >= start
    final = t >= t[-1] - 2
    rate = float(band[tracking].mean())
    p95 = float(np.percentile(error[tracking], 95))
    raw = read(trial / "pilot_metrics.json")
    checks = dict(raw["checks"])
    checks.update(tracking=rate >= 0.75, facing=p95 <= 15.0)
    np.testing.assert_allclose(
        [raw["final_distance_m"], raw["min_distance_m"]], [distance[-1], distance.min()]
    )
    assert checks["final"] == bool(band[final].all())
    mid, dr, dv = radial_travel(t, robot, visitor)
    active = (mid >= pilot["walk_start_s"]) & (mid < pilot["walk_end_s"])
    incoming = active & (dv / 0.1 > 0.02)
    during = float(dr[incoming].sum())
    simultaneous = float(0.1 * np.sum(incoming & (dr / 0.1 > 0.02)))
    if mutual:
        # Replace the old near-person retreat-response check for a distant mutual approach.
        checks["response"] = during >= 0.12
    else:
        np.testing.assert_allclose(
            [rate, p95], [raw["tracking_in_band_fraction"], raw["facing_p95_deg"]]
        )
    visitor_travel = float(np.linalg.norm(visitor[-1] - visitor[0]))
    if pilot["speed_m_s"] == 0:
        np.testing.assert_allclose(visitor, np.broadcast_to(visitor[0], visitor.shape), atol=1e-7)
    else:
        expected = (pilot["walk_end_s"] - pilot["walk_start_s"] - pilot["motion_ramp_s"]) * pilot[
            "speed_m_s"
        ]
        np.testing.assert_allclose(visitor_travel, expected, atol=0.001)
    hit = np.flatnonzero(band)
    rec = dict(
        case=case,
        repeat=repeat,
        trial=trial.name,
        checkpoint_sha256=CHECKPOINT,
        initial_m=float(distance[0]),
        final_m=float(distance[-1]),
        minimum_m=float(distance.min()),
        final_2s_range_m=[float(distance[final].min()), float(distance[final].max())],
        tracking_from_s=start,
        in_band_pct=100 * rate,
        facing_p95_deg=p95,
        first_in_band_s=float(t[hit[0]]) if len(hit) else None,
        contact_samples=int(contact.sum()),
        minimum_pelvis_height_m=float(height.min()),
        visitor_travel_m=visitor_travel,
        robot_radial_travel_m=float(dr.sum()),
        robot_radial_during_incoming_m=during,
        simultaneous_closing_s=simultaneous,
        checks=checks,
        passed=all(checks.values()),
        pilot_scores=raw,
        publications=native["publications"],
        cached_kept=native["kept_suffix"],
        skill_heading_resets=native["heading_reset"],
    )
    np.savetxt(
        out / f"{label}_trace.csv",
        np.column_stack([t, distance, error, robot, visitor, contact]),
        delimiter=",",
        header="time_s,gap_m,facing_error_deg,robot_x,robot_y,visitor_x,visitor_y,contact",
        comments="",
        fmt="%.8f",
    )
    return rec, t, distance, error


def main(out):
    results = []
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 9.3), sharex=True, sharey=True)
    facing, faxes = plt.subplots(3, 2, figsize=(11.6, 9.3), sharex=True, sharey=True)
    for case, title, ax, fx in zip(CASES, TITLES, axes.flat, faxes.flat):
        for r, color in ((1, "#1e6185"), (2, "#c36a2d")):
            rec, t, distance, error = measure(out, case, r)
            results.append(rec)
            for panel, values in ((ax, distance), (fx, error)):
                panel.plot(t, values, color=color, label=f"Repeat {r}", lw=1.6)
        ax.axhspan(0.8, 1.0, color="#72ae88", alpha=0.18)
        ax.axhline(0.9, color="#52745f", lw=0.7, ls="--")
        fx.axhspan(0, 15, color="#72ae88", alpha=0.18)
        for panel in (ax, fx):
            panel.axvline(rec["tracking_from_s"], color="#777", ls=":", lw=0.9)
            panel.set_title(title)
            panel.grid(axis="y", alpha=0.18)
            panel.set_xlim(0, 16)
    for f, axs, title, ylabel, name in (
        (
            fig,
            axes,
            "Everyday approach · measured separation",
            "Pelvis to visitor (m)",
            "distance.png",
        ),
        (
            facing,
            faxes,
            "Everyday approach · measured facing error",
            "Torso to visitor bearing (degrees)",
            "facing.png",
        ),
    ):
        axs[0, 0].set_ylim(bottom=0)
        f.suptitle(title, fontsize=18, fontweight="bold", y=0.99)
        f.text(0.5, 0.94, "Dotted line marks the start of tracking evaluation", ha="center")
        f.legend(
            *axs[0, 0].get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.93),
            ncol=2,
            frameon=False,
        )
        f.supxlabel("Time from skill start (s)")
        f.supylabel(ylabel)
        f.tight_layout(rect=(0.02, 0.025, 1, 0.88))
        f.savefig(out / name, dpi=150)
        plt.close(f)
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    main(p.parse_args().bundle)
