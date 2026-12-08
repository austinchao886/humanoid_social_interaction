"""Compare randomized stationary and mutual approaches on the measured simulation clock."""

import sys
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluation.scripts.assess_daily_approach import trial_for, radial_travel
from evaluation.scripts.assess_cache_resend import audit_native
from common.scripts.config import read_yaml_config

def main(bundle):
    design = json.loads((bundle / "design.json").read_text())
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharey="row", layout="constrained")
    colors = {"static": "#0e667d", "mutual": "#c46834"}
    for case in design["cases"]:
        label = case["label"]
        motion = case["motion"]
        trial = trial_for(bundle, label)
        config = read_yaml_config(bundle / (label + ".yaml"))
        assert read_yaml_config(trial / "scenario.yaml") == config
        assert (
            hashlib.sha256(Path(config["checkpoint"]).read_bytes()).hexdigest()
            == design["checkpoint_sha256"]
        )
        audit = {}
        full = (trial / "trial.json").is_file()
        reason = None
        if full:
            meta = json.loads((trial / "trial.json").read_text())
            assert (
                meta["settings"] == config
                and meta["checkpoint_sha256"] == design["checkpoint_sha256"]
            )
            assert meta["samples"] == case["seconds"] * 50
            with np.load(trial / "yaw_trace.npz") as data:
                np.testing.assert_array_equal(
                    data["decision_tick"], np.arange(0, meta["samples"], 20)
                )
                np.testing.assert_array_equal(
                    data["publish_tick"], np.arange(0, meta["samples"], 10)
                )
                audit = audit_native(trial, data, bundle / (label + "_packets.csv"))
            assert audit["heading_reset"] == 0 and audit["kept_suffix"] == len(
                range(10, meta["samples"], 20)
            )
        else:
            reason = json.loads((trial / "pilot_metrics.json").read_text()).get("reason")
            if not reason or "Unstable simulated robot" not in reason:
                raise ValueError(f"{label} missing completion or documented physical stop")
        with np.load(trial / "pilot_trajectory.npz") as z:
            t = z["time_s"]
            q = z["qpos"]
            xy = q[:, :2]
            vp = z["visitor_xy_yaw"][:, :2]
            angle = z["torso_yaw"]
            contact = z["contact"]
        np.testing.assert_allclose(t, np.arange(len(t)) / 200.0, atol=1e-6, rtol=0.0)
        delta = vp - xy
        gap = np.linalg.norm(delta, axis=1)
        bearing = np.arctan2(delta[:, 1], delta[:, 0])
        err = np.rad2deg(np.arctan2(np.sin(bearing - angle), np.cos(bearing - angle)))
        assert abs(gap[0] - case["distance_m"]) < 0.001
        visitor_travel = float(np.linalg.norm(vp[-1] - vp[0]))
        if full:
            assert len(t) == 200 * case["seconds"]
            assert abs(visitor_travel - case["visitor_excursion_m"]) < 0.001
        elif motion == "static":
            assert visitor_travel < 0.001
        m, dr, dv = radial_travel(t, xy, vp)
        active = dv / 0.1 > 0.02
        together = (dr / 0.1 > 0.02) & active
        robot_during = float(dr[active].sum())
        both_s = round(0.1 * sum(together), 3)
        tail = np.arange(max(0, len(t) - 401), len(t))
        band = (gap >= 0.8) & (gap <= 1)
        drift = float(np.linalg.norm(xy[tail] - xy[tail[0]], axis=1).max())
        speed = float(
            np.percentile(
                np.linalg.norm(xy[tail] - xy[np.maximum(0, tail - 80)], axis=1) / 0.4, 95
            )
        )
        goal = bool(
            full
            and band[tail].all()
            and (np.abs(err[tail]) <= 15).all()
            and not np.any(contact)
            and drift <= 0.05
            and speed <= 0.06
            and (motion == "static" or robot_during >= 0.12)
        )
        row = dict(
            **case,
            trial=trial.name,
            full=full,
            abort=reason,
            measured_s=float(t[-1]),
            final_m=float(gap[-1]),
            min_m=float(gap.min()),
            max_end_abs_heading_deg=float(abs(err[tail]).max()),
            final_heading_deg=float(err[-1]),
            drift_m=drift,
            speed_p95_m_s=speed,
            first_in_band_s=float(t[np.flatnonzero(band)[0]]) if np.any(band) else None,
            robot_toward_m=float(dr.sum()),
            visitor_travel_m=visitor_travel,
            robot_during_incoming_m=robot_during,
            simultaneously_approaching_s=both_s,
            contact_samples=int(contact.sum()),
            pass_goal=goal,
            native_packets=audit.get("publications"),
            heading_resets=audit.get("heading_reset"),
        )
        rows.append(row)
        a, b = axes[:, int(label.split("_")[-1])]
        name = "Stationary" if motion == "static" else "Both approach"
        for panel, curve in ((a, gap), (b, abs(err))):
            panel.plot(t, curve, c=colors[motion], lw=1.35, label=name)
            if not full:
                panel.plot(t[-1], curve[-1], "x", c=colors[motion])
        a.set_title(f"Start at {case['distance_m']:.2f} m")
        if motion == "static":
            a.axhspan(0.8, 1.0, color="#b2dcc3", alpha=0.7)
            b.axhspan(0, 15, color="#b2dcc3", alpha=0.7)
            for panel in (a, b):
                panel.set_xlim(0, case["seconds"])
                panel.grid(axis="y", alpha=0.25)
                panel.spines[["top", "right"]].set_visible(False)
        np.savetxt(
            bundle / (label + "_trace.csv"),
            np.c_[t, gap, err, xy, vp, contact],
            fmt="%.7f",
            delimiter=",",
            header="elapsed_s,gap_m,signed_torso_error_deg,robot_x,robot_y,visitor_x,visitor_y,contact",
            comments="",
        )
    axes[0, 0].set_ylabel("Pelvis to visitor (m)")
    axes[1, 0].set_ylabel("Absolute torso error (deg)")
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(bottom=0)
    axes[0, 0].legend(loc="best", frameon=False)
    fig.suptitle("Autonomous approach from randomized distances | step 1200")
    fig.supxlabel("Time since skill start (s)")
    fig.savefig(bundle / "range_results.png", dpi=155)
    (bundle / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(
            r["label"],
            r["full"],
            *(
                round(r[k], 3)
                for k in (
                    "final_m",
                    "robot_toward_m",
                    "visitor_travel_m",
                    "max_end_abs_heading_deg",
                )
            ),
            r["pass_goal"],
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
