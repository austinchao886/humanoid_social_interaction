"""Plot and replay the same measured MuJoCo trajectory from an approach capture."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene


def render(raw):
    cfg = yaml.safe_load((raw / "settings.yaml").read_text())["approach_visitor"]
    with np.load(raw / "physics.npz", allow_pickle=False) as archive:
        times = archive["time_s"]
        poses = archive["qpos"]
        visitor = archive["visitor_xy_yaw"]
        phases = archive["response_phase"] if "response_phase" in archive else None
        phase_times = archive["commands"][:, 0] if phases is not None else None
        route = cfg.get("route_id")
        if route:
            released = np.flatnonzero(~archive["aligning"])
            release_s = archive["commands"][released[0], 0] if released.size else times[-1]
    transfer = None
    if "takeover" in cfg:
        transfer = json.loads((raw / "intervention.json").read_text())["request_s"]
    distance = np.linalg.norm(visitor[:, :2] - poses[:, :2], axis=1)
    target = cfg["desired_distance_m"]
    with (raw / "distance.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "time_s",
                "pelvis_x_m",
                "pelvis_y_m",
                "visitor_x_m",
                "visitor_y_m",
                "visitor_yaw_rad",
                "distance_m",
            ]
        )
        writer.writerows(zip(times, *poses[:, :2].T, *visitor.T, distance))
    fig, ax = plt.subplots(figsize=(10.8, 4.4), constrained_layout=True)
    ax.axhspan(target - 0.1, target + 0.1, color="#53956a", alpha=0.14, label="0.80–1.00 m")
    if route:
        ax.axvspan(0, release_s, color="#c78e32", alpha=0.13, label="G1 turns")
    else:
        ax.axvspan(cfg["turn_start_s"], cfg["turn_end_s"], color="#c78e32", alpha=0.13,
                   label="Visitor turns")
    if not route or cfg["speed_m_s"] > 0:
        ax.axvspan(cfg["walk_start_s"], cfg["walk_end_s"], color="#3875ad", alpha=0.09,
                   label="Visitor approaches" if route else "Visitor walks away")
    ax.axhline(target, color="#397249", ls="--", lw=1, label="0.90 m target")
    ax.plot(times, distance, color="#123654", lw=1.8, label="Measured distance")
    ax.set(
        xlim=(0, times[-1]),
        xlabel="Simulation time (s)",
        ylabel="Horizontal distance (m)",
        title="G1 pelvis to visitor · measured MuJoCo trajectory",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd")
    ax.legend(loc="upper right", frameon=False, ncol=2)
    fig.savefig(raw / "distance.png", dpi=165)
    plt.close(fig)

    scene = ReplayScene(cfg["scene"])
    view = CameraView([1.6, 0, 0.78], 104, -13, 5.1)
    if route:
        all_xy = np.vstack([poses[:, :2], visitor[:, :2]])
        center = (all_xy.min(axis=0) + all_xy.max(axis=0)) * 0.5
        view = CameraView([*center, 0.65], 105 + cfg["bearing_deg"], -26, 4.4)
    if phases is not None:
        view = CameraView([*center, 0.60], 40, -55, 4.9)
    width, height, fps = 960, 544, 25
    writer = cv2.VideoWriter(
        str(raw / "replay.capture.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("Could not open replay video")
    try:
        with scene.open_renderer(width=width, height=height) as renderer:
            for t in np.arange(0, times[-1], 1 / fps):
                i = min(len(times) - 1, np.searchsorted(times, t))
                renderer.set_pose(poses[i], visitor[i])
                image = cv2.cvtColor(renderer.render(view), cv2.COLOR_RGB2BGR)
                if route:
                    if t < release_s:
                        phase = "G1 turns toward visitor"
                    elif cfg["speed_m_s"] and cfg["walk_start_s"] <= t < cfg["walk_end_s"]:
                        phase = "Incoming visitor"
                    else:
                        phase = "Stationary visitor"
                elif t < cfg["turn_start_s"]:
                    phase = "Approach & settle"
                elif t < cfg["turn_end_s"]:
                    phase = "Visitor turns in place"
                elif t < cfg["walk_start_s"]:
                    phase = "Hold"
                elif t < cfg["walk_end_s"]:
                    phase = "Visitor walks away"
                else:
                    phase = "Follow & settle"
                if route:
                    phase = f"{route.replace('_', ' ')}  |  {phase}"
                if phases is not None:
                    command_index = max(0, np.searchsorted(phase_times, t, side="right") - 1)
                    current = phases[command_index]
                    phase = f"{route.replace('_',' ')}  |  {current}"
                if transfer is not None:
                    owner = "learner" if t < transfer else "teacher requested"
                    phase = f"{route.replace('_', ' ')} | {owner}"
                cv2.rectangle(image, (0, 0), (width, 41), (40, 35, 28), -1)
                cv2.putText(
                    image,
                    phase,
                    (18, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    image,
                    f"{times[i]:5.2f} s   |   {distance[i]:.2f} m",
                    (680, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                writer.write(image)
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    render(parser.parse_args().raw)
