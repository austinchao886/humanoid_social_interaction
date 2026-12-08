"""Align live policy forecasts, published SONIC windows and measured yaw on one clock."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from evaluation.scripts.yaw_reset_events import reset_events


CHECKPOINT = "a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d"
CHANNELS = ("bearing", "raw_model", "sent", "native", "pelvis", "torso")
MODES = ("current", "model")


def read(path):
    return json.loads(path.read_text())


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def yaw(q):
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def angle_error(a, b):
    return np.rad2deg(np.abs(wrap(a - b)))


def trial_dir(out, mode, start, repeat):
    first_line = (out / f"{mode}_{start}_{repeat}.log").read_text().splitlines()[0]
    if not first_line.startswith("Trial output: "):
        raise ValueError(first_line)
    return out.parent / Path(first_line.split(": ", 1)[1]).name


def clocked(folder):
    config = read(folder / "trial.json")
    assert config["checkpoint_sha256"] == CHECKPOINT
    settings = config["settings"]
    assert settings["replan_ticks"] == settings["paired_start"]["replan_ticks"] == 20
    assert settings["paired_start"]["fork_tick"] == 0
    assert settings["pilot"]["route_id"] == "pass_left" and config["nominal_hz"] == 50
    with np.load(folder / "pilot_trajectory.npz") as physics, np.load(
        folder / "yaw_trace.npz"
    ) as z:
        n = config["samples"]
        ticks = np.arange(n)
        times = ticks / 50.0
        physics_t = physics["time_s"]
        idx = np.searchsorted(physics_t, times - 1e-8)
        np.testing.assert_allclose(physics_t[idx], times, rtol=0, atol=1e-8)
        delta = physics["visitor_xy_yaw"][idx, :2] - physics["qpos"][idx, :2]
        bearing = np.arctan2(delta[:, 1], delta[:, 0])
        pelvis = yaw(physics["qpos"][idx, 3:7])
        torso = physics["torso_yaw"][idx]
        decisions = z["decision_tick"]
        publications = z["publish_tick"]
        np.testing.assert_equal(decisions, np.arange(0, n, 20))
        np.testing.assert_equal(publications, np.arange(0, n, 10))
        knots = z["world_yaw_knots"]
        np.testing.assert_allclose(z["raw_yaw"][:, 5::5], knots, rtol=0, atol=2e-6)
        d = np.searchsorted(decisions, ticks, side="right") - 1
        p = np.searchsorted(publications, ticks, side="right") - 1
        start = np.r_[0, np.cumsum(z["length"])[:-1]]
        local = ticks - z["first_tick"][p]
        assert (local >= 0).all() and (local < z["length"][p]).all()
        raw = z["raw_yaw"][d, ticks - decisions[d]]
        quats = z["published_quat"]
        sent = yaw(quats[start[p] + local])
        np.testing.assert_allclose(np.linalg.norm(quats, axis=1), 1.0, atol=2e-6)
        nt = z["native_time_s"]
        assert np.all(np.diff(nt) > 0) and np.all(np.diff(z["native_index"]) > 0)
        assert nt[0] < 0.08 and nt[-1] > times[-1] - 0.08 and np.max(np.diff(nt)) < 0.15
        native = np.interp(
            times, nt, np.unwrap(yaw(z["native_target_quat"])), left=np.nan, right=np.nan
        )
        values = dict(
            bearing=bearing, raw_model=raw, sent=sent, native=native, pelvis=pelvis, torso=torso
        )
        horizons = {}
        for h in (5, 20, 60):
            valid = decisions + h < n
            future = decisions[valid] + h
            packet_index = np.searchsorted(publications, decisions[valid])
            offset = decisions[valid] + h - z["first_tick"][packet_index]
            assert (offset < z["length"][packet_index]).all()
            sent_future = yaw(quats[start[packet_index] + offset])
            predicted = knots[valid, h // 5 - 1]
            horizons[h] = np.column_stack(
                (
                    decisions[valid] / 50.0,
                    future / 50.0,
                    predicted,
                    sent_future,
                    bearing[future],
                    pelvis[decisions[valid]],
                    torso[future],
                )
            )
        raw_first = z["raw_yaw"][0].copy()
        native_coverage = dict(
            samples=len(nt),
            max_match_rad=float(z["native_match_rad"].max()),
            max_gap_s=float(np.diff(nt).max()),
        )
    return times, values, horizons, raw_first, native_coverage


def continuous(values, origin):
    valid = np.isfinite(values)
    if not np.any(valid):
        return values
    result = np.full(len(values), np.nan)
    result[valid] = np.degrees(np.unwrap(wrap(values[valid] - origin)))
    return result


def summarize(values, t, metrics, horizons):
    crossing = metrics.get("pass_time_s")
    times = {"4.5s": 4.5, "8s": 8.0, "12s": 12.0, "16s": 16.0}
    if crossing is not None:
        times["pass"] = crossing
    snapshots = {}
    for label, seconds in times.items():
        ix = int(np.abs(t - seconds).argmin())
        snapshots[label] = {k: float(np.degrees(wrap(v[ix]))) for k, v in values.items()}
    if crossing is None:
        return dict(
            snapshots_world_deg=snapshots,
            post_pass_stage_abs_error_deg=None,
            post_pass_forecasts=None,
        )
    phase = t >= crossing
    details = {}
    for a, b in (
        ("bearing", "raw_model"),
        ("raw_model", "sent"),
        ("sent", "native"),
        ("native", "pelvis"),
        ("pelvis", "torso"),
        ("bearing", "torso"),
    ):
        err = angle_error(values[a][phase], values[b][phase])
        details[f"{a}_vs_{b}"] = dict(
            median=float(np.nanmedian(err)), p95=float(np.nanpercentile(err, 95))
        )
    forecasts = {}
    for h, rows in horizons.items():
        window = rows[rows[:, 0] >= crossing]
        forecasts[f"{h/50:.1f}s"] = dict(
            median_model_turn_deg=float(np.degrees(np.median(wrap(window[:, 2] - window[:, 5])))),
            median_sent_turn_deg=float(np.degrees(np.median(wrap(window[:, 3] - window[:, 5])))),
            median_bearing_from_pelvis_deg=float(
                np.degrees(np.median(wrap(window[:, 4] - window[:, 5])))
            ),
            p95_model_vs_sent_deg=float(np.percentile(angle_error(window[:, 2], window[:, 3]), 95)),
        )
    return dict(
        snapshots_world_deg=snapshots,
        post_pass_stage_abs_error_deg=details,
        post_pass_forecasts=forecasts,
    )


def panel(out, repeat, observations):
    styles = {
        "bearing": ("#182c40", "-", 2.0),
        "raw_model": ("#ce6a05", "--", 1.6),
        "sent": ("#246dba", "-", 1.6),
        "native": ("#c14672", "-.", 1.6),
        "pelvis": ("#9974ae", ":", 1.4),
        "torso": ("#00846c", "-", 1.9),
    }
    names = {
        "bearing": "Visitor bearing",
        "raw_model": "Model forecast",
        "sent": "Sent to SONIC",
        "native": "SONIC internal target",
        "pelvis": "Measured pelvis",
        "torso": "Measured torso",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.1), sharex=True, sharey="row")
    for i, g in enumerate(("A", "B")):
        for j, mode in enumerate(MODES):
            t, v, m = observations[mode, g, repeat]
            ax = axes[i, j]
            for key, (c, ls, w) in styles.items():
                ax.plot(t, continuous(v[key], v["pelvis"][0]), color=c, ls=ls, lw=w)
            ax.axvline(2.5, lw=0.8, color=".7", ls=":")
            if "pass_time_s" in m:
                p = m["pass_time_s"]
                ax.axvline(p, lw=0.9, color=".48", ls="--")
                ax.text(
                    p + 0.12,
                    0.04,
                    "pass",
                    transform=ax.get_xaxis_transform(),
                    fontsize=9,
                    color=".32",
                )
            if i == 0:
                ax.set_title("Current output" if j == 0 else "Model pelvis yaw", weight="bold")
            if j == 0:
                ax.set_ylabel(
                    f"Start {g} · "
                    + ("0.99 m / +6°" if g == "A" else "1.02 m / −8°")
                    + "\nYaw (degrees)"
                )
            if i == 1:
                ax.set_xlabel("Simulation time (s)")
            ax.set_xlim(0, 16.5)
            ax.grid(True, alpha=0.22)
    fig.suptitle(
        f"Left yield · heading through the pipeline · matched repetition {repeat}",
        fontsize=17,
        weight="bold",
        y=0.985,
    )
    handles = [
        Line2D([], [], color=c, ls=ls, lw=w, label=names[k]) for k, (c, ls, w) in styles.items()
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.947), ncol=3, frameon=False
    )
    fig.text(
        0.5,
        0.022,
        "Zero = initial pelvis yaw. Forecasts and outgoing windows are evaluated at their target frame. Dashed vertical line = visitor passes G1.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=[0.005, 0.05, 0.995, 0.897])
    fig.savefig(out / f"yaw_repeat_{repeat}.png", dpi=150)
    plt.close(fig)


def assess(out):
    observations = {}
    scores = {}
    for g in ("A", "B"):
        for r in (1, 2):
            common = {}
            for mode in MODES:
                folder = trial_dir(out, mode, g, r)
                cfg = read(folder / "trial.json")["settings"].copy()
                assert cfg.pop("pelvis_yaw_study") == mode
                pair = cfg.pop("paired_start")
                assert ("source" in pair) == (mode == "model")
                fork = read(folder / "fork.json")["fork_digest"]
                t, v, horizons, raw_first, coverage = clocked(folder)
                with np.load(folder / "fork_plan.npz") as plan:
                    initial_pose = plan["pose"]
                if mode == "current":
                    common = dict(cfg=cfg, fork=fork, raw=raw_first, pose=initial_pose)
                else:
                    assert cfg == common["cfg"] and fork == common["fork"]
                    np.testing.assert_equal(raw_first, common["raw"])
                    np.testing.assert_equal(initial_pose[:, :31], common["pose"][:, :31])
                assert (cfg["pilot"]["initial_distance_m"], cfg["pilot"]["bearing_deg"]) == (
                    (0.99, 6) if g == "A" else (1.02, -8)
                )
                metrics = read(folder / "pilot_metrics.json")
                step = read(folder / "first_step.json")
                key = f"{mode}_{g}_{r}"
                angles = np.column_stack([t] + [continuous(v[k], v["pelvis"][0]) for k in CHANNELS])
                np.savetxt(
                    out / f"{key}_heading.csv",
                    angles,
                    delimiter=",",
                    comments="",
                    fmt="%.7f",
                    header="time_s," + ",".join(k + "_deg" for k in CHANNELS),
                )
                data = np.vstack(
                    [
                        np.column_stack((np.full(len(a), h / 50.0), a[:, :2], np.degrees(a[:, 2:])))
                        for h, a in horizons.items()
                    ]
                )
                np.savetxt(
                    out / f"{key}_forecasts.csv",
                    data,
                    delimiter=",",
                    comments="",
                    fmt="%.7f",
                    header="horizon_s,issue_s,target_s,model_world_deg,sent_world_deg,visitor_bearing_at_target_deg,pelvis_at_issue_deg,torso_at_target_deg",
                )
                resets = reset_events(folder)
                np.savetxt(
                    out / f"{key}_resets.csv",
                    resets,
                    delimiter=",",
                    comments="",
                    fmt="%.7f",
                    header="publish_s,window_end_frame,reset_robot_deg,reset_reference_deg,reset_offset_deg,matched_local_frame,wire_vs_reset_quat_deg",
                )
                observations[mode, g, r] = t, v, metrics
                scores[key] = dict(
                    trial=folder.name,
                    fork=fork,
                    route=metrics,
                    first_step=step,
                    native_coverage=coverage,
                    cached_heading_resets=len(resets),
                    max_wire_reset_quat_error_deg=float(resets[:, -1].max()),
                    **summarize(v, t, metrics, horizons),
                )
    for repeat in (1, 2):
        panel(out, repeat, observations)
    (out / "summary.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    assess(parser.parse_args().directory)
