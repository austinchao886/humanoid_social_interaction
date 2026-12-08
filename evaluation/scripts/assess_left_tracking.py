"""Locate left-yield differences in model poses, published poses, native playback and measured physics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from evaluation.scripts.assess_cache_resend import audit_native
from evaluation.scripts.assess_pelvis_yaw import CHECKPOINT, read, trial_dir, wrap
from evaluation.scripts.lateral_kinematics import SupportKinematics

STAGES = ("raw", "sent", "native", "measured_fk")


def euler_quat(pose):
    return Rotation.from_euler("xyz", pose[:, 29:32]).as_quat()[:, [3, 0, 1, 2]]


def adjacent(values):
    return values[:-1], values[1:]


def cumulative(delta):
    return np.r_[0.0, np.cumsum(delta)]


def bundle(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def native_on_ticks(signal, yaw, t):
    nt = signal["native_time_s"]
    np.testing.assert_array_equal(signal["native_index"], yaw["native_index"])
    np.testing.assert_array_equal(nt, yaw["native_time_s"])
    np.testing.assert_array_equal(np.diff(yaw["native_index"]), 1)
    assert nt[0] <= 0.04 and nt[-1] >= t[-1] - 0.04
    assert np.all(np.diff(nt) > 0) and np.max(np.diff(nt)) < 0.041
    q = np.column_stack([np.interp(t, nt, col) for col in signal["native_reference"].T])
    rotation = Rotation.from_quat(yaw["native_target_quat"][:, [1, 2, 3, 0]])
    quat = Slerp(nt, rotation)(np.clip(t, nt[0], nt[-1])).as_quat()[:, [3, 0, 1, 2]]
    return q, quat


def playback_delay(signal, yaw, sent):
    # Repeated cached copies share global frame numbers. Exclude nonunique matches across frames.
    frame = np.concatenate(
        [first + np.arange(n) for first, n in zip(yaw["first_tick"], yaw["length"])]
    )
    issued = np.repeat(yaw["publish_tick"] / 50.0, yaw["length"])
    nt = signal["native_time_s"]
    matches = cKDTree(sent).query_ball_point(signal["native_reference"], 3e-6)
    delay = np.full(len(nt), np.nan)
    for i, candidates in enumerate(matches):
        # Associate a packet with its measured physics pose within one control tick.
        eligible = [j for j in candidates if issued[j] <= nt[i] + 0.020001]
        frames = np.unique(frame[eligible])
        if len(frames) == 1:
            delay[i] = 1000 * (nt[i] - frames[0] / 50)
    return delay


def trace(out, g, r):
    trial = trial_dir(out, "keep", g, r)
    name = f"{g}_{r}"
    meta = read(trial / "trial.json")
    cfg = meta["settings"]
    assert meta["checkpoint_sha256"] == CHECKPOINT and meta["samples"] == 825
    assert cfg["keep_cached_heading"] and cfg["resend_cached_window"]
    assert cfg["pelvis_yaw_study"] == "model" and cfg["replan_ticks"] == 20
    m = read(trial / "pilot_metrics.json")
    phys = bundle(trial / "pilot_trajectory.npz")
    plan = bundle(trial / "lateral_plans.npz")
    y = bundle(trial / "yaw_trace.npz")
    signal = bundle(trial / "motion_signals.npz")
    count = meta["samples"]
    tick = np.arange(count)
    np.testing.assert_array_equal(y["decision_tick"], tick[::20])
    np.testing.assert_array_equal(y["publish_tick"], tick[::10])
    counts = audit_native(trial, y, out / f"{name}_packets.csv")
    assert counts["kept_suffix"] == counts["cursor_restart"] == 41
    assert counts["heading_reset"] == counts["frame_zero_anchor"] == 0

    t = tick / 50
    phy_t = phys["time_s"]
    np.testing.assert_allclose(phy_t, np.arange(count * 4) / 200, rtol=0, atol=1e-8)
    qpos = phys["qpos"]
    xy = qpos[:, :2]
    visitor = phys["visitor_xy_yaw"][:, :2]
    course = visitor[-1] - visitor[0]
    axis = np.array([course[1], -course[0]]) / np.linalg.norm(course)
    lateral = (xy - xy[0]) @ axis
    delta = visitor - xy
    error = np.rad2deg(abs(wrap(np.arctan2(delta[:, 1], delta[:, 0]) - phys["torso_yaw"])))
    pass_idx = int(np.abs(phy_t - m["pass_time_s"]).argmin())
    np.testing.assert_allclose(lateral[pass_idx], m["signed_lateral_shift_at_pass_m"], atol=1e-8)
    np.testing.assert_allclose(
        np.percentile(error[phy_t >= cfg["pilot"]["walk_start_s"]], 95),
        m["facing_p95_deg"],
        atol=1e-7,
    )
    np.savetxt(
        out / f"{name}_physics.csv",
        np.column_stack([phy_t, lateral, error, phys["contact"]]),
        delimiter=",",
        comments="",
        fmt="%.8f",
        header="time_s,pelvis_shift_m,facing_error_deg,contact",
    )

    raw = plan["raw_pose"]
    assert raw.shape == (42, 61, 32)
    np.testing.assert_allclose(raw[:, :, 31], y["raw_yaw"], atol=1e-10, rtol=0)
    kin = SupportKinematics(cfg["scene"], signal["names"])
    np.testing.assert_allclose(raw[:, 0, :29], qpos[::80, kin.address], atol=2e-6, rtol=0)
    starts = np.r_[0, np.cumsum(y["length"])[:-1]]
    idx = tick // 10
    actual = starts[idx] + tick - y["first_tick"][idx]
    sent = plan["sent_joints"]
    sq = y["published_quat"]
    np.testing.assert_allclose(sent[actual], signal["tick_reference"], atol=5e-7, rtol=0)
    for i in range(1, len(starts), 2):
        # Verify every cached suffix, including the joint order and frame numbering, at wire precision.
        end = starts[i] + y["length"][i]
        np.testing.assert_array_equal(
            sent[starts[i] : end], sent[starts[i] - y["length"][i] : starts[i]]
        )
    native, native_quat = native_on_ticks(signal, y, t)
    measured = qpos[::4, kin.address]
    nqrows = np.rint(200 * signal["native_time_s"]).astype(int)
    np.testing.assert_allclose(
        signal["native_measured"], qpos[nqrows][:, kin.address], atol=2e-6, rtol=0
    )

    points, weights = kin.supports(qpos[2:-2:4])
    i = tick[:-1]
    raw_pair = [raw[i // 20, i % 20 + j] for j in (0, 1)]
    steps = dict(
        raw=kin.increments(
            [v[:, :29] for v in raw_pair], [euler_quat(v) for v in raw_pair], points, weights, axis
        ),
        sent=kin.increments(
            [sent[actual[:-1] + j] for j in (0, 1)],
            [sq[actual[:-1] + j] for j in (0, 1)],
            points,
            weights,
            axis,
        ),
        native=kin.increments(adjacent(native), adjacent(native_quat), points, weights, axis),
        measured_fk=kin.increments(
            adjacent(measured), adjacent(qpos[::4, 3:7]), points, weights, axis
        ),
    )
    series = {key: cumulative(value) for key, value in steps.items()}
    series["pelvis"] = lateral[::4]
    is_leg = np.array(
        [any(part in str(n) for part in ("_hip_", "_knee_", "_ankle_")) for n in signal["names"]]
    )
    assert is_leg.sum() == 12
    delay = playback_delay(signal, y, sent)
    leg_error = np.rad2deg(
        signal["native_reference"][:, is_leg] - signal["native_measured"][:, is_leg]
    )
    np.savetxt(
        out / f"{name}_lateral.csv",
        np.column_stack(
            [t, *series.values(), np.r_[weights[:, 0], np.nan], np.r_[weights[:, 1], np.nan]]
        ),
        delimiter=",",
        comments="",
        fmt="%.8f",
        header="time_s,raw_fk_m,sent_fk_m,native_fk_m,measured_fk_m,actual_pelvis_m,left_support_weight,right_support_weight",
    )
    # Separate the direction-independent size of the predicted ankle motion from actual stepping.
    origin = np.zeros((len(raw), 2, 3))
    ankle_change = kin.positions(
        raw[:, 20, :29], euler_quat(raw[:, 20]), origin, axis
    ) - kin.positions(raw[:, 0, :29], euler_quat(raw[:, 0]), origin, axis)
    horizon = np.max(np.abs(ankle_change), axis=1)
    segments = {}
    for label, start, end in (
        ("to_pass", 0, m["pass_time_s"]),
        ("walking_to_pass", 2.5, m["pass_time_s"]),
        ("common_window", 4.5, 8.0),
    ):
        lo, hi = np.rint(np.array([start, end]) * 50).astype(int)
        mask = (signal["native_time_s"] >= start) & (signal["native_time_s"] <= end)
        issuance = (y["decision_tick"] / 50 >= start) & ((y["decision_tick"] + 20) / 50 <= end)
        segments[label] = dict(
            start_s=start,
            end_s=end,
            **{key: float(val[hi] - val[lo]) for key, val in series.items()},
            unsupported_intervals=int((weights[lo:hi].sum(axis=1) == 0).sum()),
            playback_median_delay_ms=float(np.nanmedian(delay[mask])),
            matched_playback_samples=int(np.isfinite(delay[mask]).sum()),
            native_samples=int(mask.sum()),
            native_leg_tracking_rmse_deg=float(np.sqrt(np.mean(leg_error[mask] ** 2))),
            raw_ankle_excursion_mean_cm=float(100 * np.mean(horizon[issuance])),
        )
    summary = dict(
        start=g,
        repeat=r,
        trial=trial.name,
        fork=read(trial / "fork.json")["fork_digest"],
        checkpoint=meta["checkpoint_sha256"],
        native_counts=counts,
        route=m,
        first_step=read(trial / "first_step.json"),
        segments=segments,
    )
    return summary, (phy_t, lateral, error), (t, series)


def plot(out, runs):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.1), sharex=True, sharey="row")
    diagnostic, panels = plt.subplots(2, 2, figsize=(11.8, 7.5), sharex=True, sharey=True)
    for row, g in enumerate("AB"):
        for col, r in enumerate((1, 2)):
            report, (t, lateral, error), (ticks, series) = runs[(g, r)]
            p = report["route"]["pass_time_s"]
            color = ("#3a64a7", "#b44c25")[row]
            label = f"Start {g}"
            for ax, curve in zip(axes[:, col], (lateral, error)):
                ax.plot(t, curve, color=color, label=label, linewidth=1.8)
                j = np.abs(t - p).argmin()
                ax.scatter(
                    t[j], curve[j], c=color, s=36, edgecolor="white", linewidth=0.6, zorder=5
                )
            ax = panels[row, col]
            for key, title, shade in zip(
                (*STAGES, "pelvis"),
                (
                    "Raw model FK",
                    "Published FK",
                    "Native target FK",
                    "Measured FK",
                    "Actual pelvis",
                ),
                ("#8264b3", "#c58129", "#318c98", "#898b90", "#25394a"),
            ):
                ax.plot(
                    ticks,
                    series[key],
                    label=title,
                    color=shade,
                    lw=2 if key == "pelvis" else 1.35,
                    ls="--" if key == "measured_fk" else "-",
                )
            ax.axvline(p, color="#64717c", ls=":", lw=1)
            ax.set_title(f"Start {g}   ·   Repeat {r}")
    for col in range(2):
        axes[0, col].set_title(f"Repeat {col+1}")
        axes[0, col].axhline(0.50, color="#6e7b76", ls="--", lw=0.9)
        axes[1, col].axhspan(0, 15, color="#43965b", alpha=0.10)
        axes[1, col].axhline(35, color="#758379", ls="--", lw=0.9)
    axes[0, 0].set_ylabel("Actual lateral shift (m)")
    axes[1, 0].set_ylabel("Absolute facing error (degrees)")
    for f, axs, title, subtitle in (
        (
            fig,
            axes,
            "Left yield with cached heading preserved",
            "Dots mark visitor passage   ·   Positive shift is to the left of the visitor lane",
        ),
        (
            diagnostic,
            panels,
            "Where lateral motion changes",
            "FK estimates use the observed supporting feet   ·   Dotted vertical line marks visitor passage",
        ),
    ):
        for ax in axs.flat:
            ax.set_xlim(0, 16.5)
            ax.grid(axis="y", alpha=0.18)
        f.suptitle(title, fontsize=17, fontweight="bold", y=0.99)
        f.text(0.5, 0.935, subtitle, ha="center", fontsize=10)
        f.legend(
            *axs[0, 0].get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.923),
            ncol=5,
            frameon=False,
        )
        f.supxlabel("Time from skill start (s)")
        f.tight_layout(rect=(0.015, 0.025, 1, 0.86))
    for ax in panels[:, 0]:
        ax.set_ylabel("Cumulative lateral shift (m)")
    fig.savefig(out / "shift_and_facing.png", dpi=145)
    diagnostic.savefig(out / "lateral_tracking.png", dpi=145)
    plt.close("all")


def main(out):
    runs = {(g, r): trace(out, g, r) for g in "AB" for r in (1, 2)}
    plot(out, runs)
    (out / "summary.json").write_text(json.dumps([v[0] for v in runs.values()], indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    main(parser.parse_args().bundle)
