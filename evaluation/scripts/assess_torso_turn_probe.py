"""Score measured pelvis-to-visitor distance and torso heading on the MuJoCo clock."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import yaml
from scipy.spatial import cKDTree


def episode(folder):
    with np.load(folder / "probe.npz") as z:
        t = z["time_s"]
        robot = z["qpos"]
        visitor = z["visitor"]
        torso = z["torso_yaw"]
        delta = visitor - robot[:, :2]
        gap = np.linalg.norm(delta, axis=1)
        err = np.rad2deg(
            np.arctan2(
                np.sin(np.arctan2(delta[:, 1], delta[:, 0]) - torso),
                np.cos(np.arctan2(delta[:, 1], delta[:, 0]) - torso),
            )
        )
        contacts = int(z["contact"].sum())
        assert np.isfinite(robot).all() and np.min(robot[:, 2]) > 0.45
        np.testing.assert_allclose(
            visitor, np.broadcast_to(visitor[0], visitor.shape), atol=0, rtol=0
        )
        state_hash = hashlib.sha256(
            np.r_[robot[0], z["root_vel"][0], z["dq"][0], torso[0]].tobytes()
        ).hexdigest()
        native = z["index"]
        distances, ix = cKDTree(z["joints"]).query(z["body_q_measured"], k=2)
        unique = (distances[:, 0] < 2e-6) & (distances[:, 1] > 2e-6)
        ii = ix[unique, 0]
        with (folder / "controller/motion_name.csv").open() as f:
            lookup = {int(r["index"]): r["motion_name"] for r in csv.DictReader(f)}
        labels = np.array([lookup[int(j)] for j in native[unique]])
        entered = np.flatnonzero(labels == "planner_motion")[0]
        assert np.all(labels[entered:] == "planner_motion") and np.all(np.diff(ii) > 0)
        first = t[ii[entered]]
        assert first < 0.3 and t[ii[-1]] >= t[-1] - 0.08
    np.testing.assert_allclose(t, np.arange(2000) / 200, rtol=0, atol=1e-10)
    cfg = yaml.safe_load((folder / "settings.yaml").read_text())["approach_visitor"]
    np.testing.assert_allclose(
        [gap[0], err[0]], [0.95, cfg["bearing_deg"]], atol=1e-6, rtol=0
    )
    band = (gap >= 0.8) & (gap <= 1.0)
    ok = band & (np.abs(err) <= 15)
    edges = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int))).reshape(-1, 2)

    def duration(a, b):
        return (b - a - 1) / 200

    spans = [
        dict(
            start=round(float(t[a]), 3),
            end=round(float(t[b - 1]), 3),
            seconds=duration(a, b),
        )
        for a, b in edges
    ]
    longest = max([s["seconds"] for s in spans], default=0.0)
    tail = spans[-1]["seconds"] if len(spans) and ok[-1] else 0.0
    last = t >= t[-1] - 2
    row = dict(
        run=folder.name,
        fork_state=state_hash,
        first_native_s=first,
        side=cfg["bearing_deg"],
        min_m=float(gap.min()),
        max_m=float(gap.max()),
        final_m=float(gap[-1]),
        final_error_deg=float(err[-1]),
        last2s_max_abs_deg=float(np.max(abs(err[last]))),
        band_whole=bool(band.all()),
        longest_joint_s=longest,
        terminal_joint_s=tail,
        spans=spans,
        contact_samples=contacts,
        passed=bool(contacts == 0 and band.all() and longest >= 2),
        terminal_passed=bool(contacts == 0 and band.all() and tail >= 2),
    )
    return row, (t, gap, err)


def assess(bundle):
    rows = []
    for p in sorted(bundle.glob("*/probe.npz")):
        r, _ = episode(p.parent)
        rows.append(r)
        print(
            r["run"],
            *[
                round(r[k], 3)
                for k in [
                    "min_m",
                    "max_m",
                    "final_error_deg",
                    "longest_joint_s",
                    "terminal_joint_s",
                ]
            ],
            r["passed"],
        )
    if not rows:
        raise ValueError(f"No completed runs in {bundle}")
    assert len({r["fork_state"] for r in rows}) == 1
    (bundle / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    assess(Path(sys.argv[1]))
