"""Compare autonomous MuJoCo traces on matched, held-out visitor schedules."""

import hashlib
import json
from pathlib import Path
import cv2
import mujoco
from execution_backend.sim.scripts.simulator import resolve_scene
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path("evaluation/outputs/approach_native_round1")
ROUTES = {
    "pass_left": "Yield left",
    "retreat_stop": "Retreat and stop",
    "pass_right": "Yield right",
}
COLORS = {"base": "#7853A1", "student": "#007967"}
CK = {
    "base": "motion_models/outputs/approach_yield_fit_v1_step2400/fixed_step.pt",
    "student": "motion_models/outputs/approach_native_round1/final.pt",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trial(model, start, route):
    prefix = (OUT / f"{model}_{start}_{route}.log").read_text().splitlines()[0]
    return Path("evaluation/outputs") / Path(prefix.removeprefix("Trial output: ")).name


def series(folder):
    with np.load(folder / "pilot_trajectory.npz") as z:
        t = z["time_s"]
        delta = z["visitor_xy_yaw"][:, :2] - z["qpos"][:, :2]
        yaw = np.arctan2(delta[:, 1], delta[:, 0]) - z["torso_yaw"]
        return np.column_stack(
            (
                t,
                np.linalg.norm(delta, axis=1),
                np.abs(np.degrees(np.arctan2(np.sin(yaw), np.cos(yaw)))),
                z["contact"],
            )
        )


def collect():
    scores = {}
    traces = {}
    for start, bearing, gap in [("A", 6, 0.99), ("B", -8, 1.02)]:
        for route in ROUTES:
            settings = None
            for model in COLORS:
                folder = trial(model, start, route)
                m = json.loads((folder / "pilot_metrics.json").read_text())
                step = json.loads((folder / "first_step.json").read_text())
                source = json.loads((folder / "trial.json").read_text())
                config = source["settings"]
                assert (
                    "paired_start" not in config
                    and "paired_probe" not in config
                    and "approach_feedback" not in config
                )
                assert (
                    config["pilot"]["bearing_deg"] == bearing
                    and config["pilot"]["initial_distance_m"] == gap
                )
                assert config["replan_ticks"] == (20 if route == "pass_left" else 10)
                assert source["checkpoint_sha256"] == digest(CK[model])
                comparable = {k: v for k, v in config.items() if k != "checkpoint"}
                if settings is not None:
                    assert settings == comparable
                settings = comparable
                data = series(folder)
                assert np.all(np.diff(data[:, 0]) > 0)
                assert np.isclose(data[:, 1].min(), m["min_distance_m"]) and np.isclose(
                    data[-1, 1], m["final_distance_m"]
                )
                assert np.isclose(
                    np.percentile(data[data[:, 0] >= config["pilot"]["walk_start_s"], 2], 95),
                    m["facing_p95_deg"],
                )
                label = f"{model}_{start}_{route}"
                np.savetxt(
                    OUT / f"{label}.csv",
                    data,
                    delimiter=",",
                    header="time_s,distance_m,abs_torso_facing_error_deg,visitor_contact",
                    fmt="%.7f",
                    comments="",
                )
                scores[label] = dict(
                    trial=folder.name,
                    checkpoint=source["checkpoint_sha256"],
                    metrics=m,
                    first_step=step,
                )
                traces[model, start, route] = data
    (OUT / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    return traces


def figures(traces):
    for col, title, unit, filename in [
        (1, "Measured visitor distance", "Pelvis to visitor (m)", "distance"),
        (2, "Measured torso facing error", "Absolute angle (deg)", "facing"),
    ]:
        fig, axes = plt.subplots(2, 3, figsize=(13.3, 7.2), sharex="col", sharey="col")
        for i, (start, origin) in enumerate([("A", "0.99 m, +6°"), ("B", "1.02 m, −8°")]):
            for j, (route, name) in enumerate(ROUTES.items()):
                ax = axes[i, j]
                if col == 1 and route == "retreat_stop":
                    ax.axhspan(0.8, 1.0, color="#dcecd8")
                    ax.axhline(0.9, lw=0.9, ls="--", color="#50814b")
                if col == 1:
                    ax.axhline(0.75, lw=0.9, ls=":", color="#aa3f32")
                else:
                    ax.axhspan(0, 15, color="#dcecd8")
                for model, color in COLORS.items():
                    v = traces[model, start, route]
                    ax.plot(v[:, 0], v[:, col], color=color, lw=1.35)
                    hit = np.flatnonzero(v[:, 3])
                    if hit.size:
                        ax.scatter(*v[hit[0], [0, col]], marker="x", s=56, color=color, zorder=4)
                ax.set_xlim(0, 14 if route == "retreat_stop" else 16.5)
                maximum = max(
                    traces[model, case, route][:, col].max()
                    for model in COLORS
                    for case in ("A", "B")
                )
                ax.set_ylim(0, 1.06 * max(maximum, 15 if col == 2 else 1))
                ax.grid(alpha=0.23)
                if i == 0:
                    ax.set_title(name, weight="bold", pad=9)
                if j == 0:
                    ax.set_ylabel(f"Start {start} · {origin}\n{unit}")
                if i == 1:
                    ax.set_xlabel("Simulation time (s)")
        fig.suptitle(title, fontsize=18, weight="bold", y=0.98)
        handles = [
            Line2D([0], [0], color=COLORS["base"], lw=2, label="Original checkpoint"),
            Line2D([0], [0], color=COLORS["student"], lw=2, label="Fine-tuned checkpoint"),
            Line2D([0], [0], marker="x", lw=0, color="#3c454b", label="First visitor contact"),
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.938), ncol=3, frameon=False
        )
        fig.text(
            0.5,
            0.018,
            (
                "Dotted line: 0.75 m minimum. Retreat band: 0.80–1.00 m."
                if col == 1
                else "Shaded band: 0–15°. Route scoring uses the 95th percentile after the visitor starts moving."
            ),
            ha="center",
            color="#4e5960",
        )
        fig.tight_layout(rect=(0, 0.048, 1, 0.875))
        fig.savefig(OUT / f"{filename}.png", dpi=150)
        plt.close(fig)


def video(start):
    physics = mujoco.MjModel.from_xml_path(
        str(resolve_scene("execution_backend/sim/scenes/g1_visitor.xml"))
    )
    pose = mujoco.MjData(physics)
    fps = 25.0
    size = (1280, 556)
    writer = cv2.VideoWriter(
        str(OUT / f"comparison_{start}.capture.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
    )
    if not writer.isOpened():
        raise OSError("Video writer did not open")

    def caption(frame, text, x, y, scale=0.66):
        cv2.putText(
            frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 244, 244), 1, cv2.LINE_AA
        )

    try:
        for route, name in ROUTES.items():
            caps = [cv2.VideoCapture(str(trial(k, start, route) / "approach.mp4")) for k in COLORS]
            states = []
            for model in COLORS:
                with np.load(trial(model, start, route) / "executed_trajectory.npz") as z:
                    states.append((z["time_s"], z["qpos"], z["visitor_xy_yaw"][:, :2]))
            try:
                rates = [cap.get(cv2.CAP_PROP_FPS) for cap in caps]
                counts = [round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in caps]
                assert rates == [fps, fps] and counts[0] == counts[1] and counts[0] > 300, (
                    rates,
                    counts,
                )
                for tick in range(counts[0]):
                    frame = np.full((size[1], size[0], 3), (32, 27, 24), np.uint8)
                    seconds = tick / fps
                    for j, (model, title) in enumerate(
                        [("base", "Original checkpoint"), ("student", "Fine-tuned checkpoint")]
                    ):
                        ok, img = caps[j].read()
                        if not ok:
                            raise OSError("Short input video")
                        x = j * 640
                        frame[48:496, x : x + 640] = img[50:498, 640:1280]
                        times, qpos, visitor = states[j]
                        idx = np.searchsorted(times, seconds + 1e-7, side="right") - 1
                        pose.qpos[:] = qpos[idx]
                        mujoco.mj_kinematics(physics, pose)
                        direction = visitor[idx] - qpos[idx, :2]
                        rot = pose.body("torso_link").xmat
                        error = np.arctan2(direction[1], direction[0]) - np.arctan2(rot[3], rot[0])
                        gap = float(np.linalg.norm(direction))
                        angle = abs(np.degrees(np.arctan2(np.sin(error), np.cos(error))))
                        caption(frame, title, x + 18, 32, 0.78)
                        caption(
                            frame,
                            f"{name}   |   Start {start}   |   {seconds:.2f} s",
                            x + 18,
                            520,
                            0.58,
                        )
                        caption(
                            frame,
                            f"Distance {gap:.2f} m    Facing error {angle:.1f} deg",
                            x + 18,
                            544,
                            0.55,
                        )
                    writer.write(frame)
            finally:
                for cap in caps:
                    cap.release()
    finally:
        writer.release()


if __name__ == "__main__":
    traces = collect()
    figures(traces)
    for start in ("A", "B"):
        video(start)
