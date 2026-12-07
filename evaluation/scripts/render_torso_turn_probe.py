"""Plot every 200 Hz sample and compose a synchronized replay of repeat one."""

import csv
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene
from evaluation.scripts.render_trial import caption
from evaluation.scripts.assess_torso_turn_probe import episode


def main(bundle, names):
    panels = []
    rows = []
    fig, axes = plt.subplots(
        2,
        len(names) * 2,
        figsize=(3.45 * len(names) * 2 + 1.0, 5.7),
        sharex=True,
        sharey="row",
        layout="constrained",
        squeeze=False,
    )
    colors = ["#176685", "#c76a22", "#34854e", "#7751a4"]
    for col, (variant, side) in enumerate(
        (name, side) for name in names for side in ("left", "right")
    ):
        files = sorted(
            p
            for p in bundle.glob(variant + "_" + side + "_*")
            if (p / "probe.npz").exists()
        )
        if not files:
            raise ValueError(f"No completed {variant}/{side} run in {bundle}")
        title = (
            ("Current Teacher" if variant == "baseline" else "Adjusted Teacher")
            + " · "
            + side.capitalize()
            + " 30°"
        )
        for i, p in enumerate(files):
            row, (t, gap, err) = episode(p)
            axes[0, col].plot(
                t, gap, c=colors[i % 4], lw=1.4, label=f"Run {p.name.split('_')[-1]}"
            )
            axes[1, col].plot(t, err, c=colors[i % 4], lw=1.4)
            rows.extend(zip([p.name] * len(t), t, gap, err))
            if i == 0:
                with np.load(p / "probe.npz") as z:
                    panels.append((title, z["qpos"], z["visitor"], gap, err))
        axes[0, col].set_title(title, fontsize=11)
        axes[0, col].axhspan(0.8, 1, color="#dcefe3")
        axes[0, col].axhline(0.9, color="#487757", lw=0.8, ls=":")
        axes[1, col].axhspan(-15, 15, color="#dcefe3")
        axes[1, col].axhline(0, color="#487757", lw=0.8, ls=":")
        axes[0, col].legend(fontsize=8, frameon=False)
        for a in axes[:, col]:
            a.grid(axis="y", color="#cdd5d7", alpha=0.5)
            a.set_xlim(0, 10)
            a.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Pelvis to visitor (m)")
    axes[1, 0].set_ylabel("Signed torso error (°)\npositive = visitor to the left")
    fig.suptitle(
        "Teacher handover at 12 s   ·   stationary visitor, 0.95 m from G1", fontsize=14
    )
    fig.supxlabel("Seconds since Native Teacher handover")
    fig.savefig(bundle / "distance_heading.png", dpi=165)
    plt.close(fig)
    with (bundle / "all_curves.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["trial", "time_s", "distance_m", "signed_torso_error_deg"])
        w.writerows(rows)
    nrows = len(names)
    fps = 25
    width = 512
    height = 288
    video = cv2.VideoWriter(
        str(bundle / "teacher_replay.capture.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (2 * width, nrows * (height + 68)),
    )
    if not video.isOpened():
        raise RuntimeError("Cannot open video")
    try:
        with ReplayScene("execution_backend/sim/scenes/g1_visitor.xml").open_renderer(
            width=width, height=height
        ) as render:
            for frame in range(250):
                j = 8 * frame
                image = np.full(
                    (nrows * (height + 68), 2 * width, 3), (37, 32, 27), np.uint8
                )
                for k, (title, q, vis, gap, err) in enumerate(panels):
                    top = (k // 2) * (height + 68)
                    left = (k % 2) * width
                    panel = image[top : top + height + 68, left : left + width]
                    centre = (q[0, :2] + vis[0]) / 2
                    render.set_pose(q[j], [*vis[j], 0])
                    offset = vis[0] - q[0, :2]
                    side_view = np.degrees(np.arctan2(offset[1], offset[0])) + 80
                    cam = CameraView([*centre, 0.66], side_view, -34, 2.85)
                    panel[29 : 29 + height] = cv2.cvtColor(
                        render.render(cam), cv2.COLOR_RGB2BGR
                    )
                    caption(
                        panel,
                        title.replace("·", "/").replace("°", " deg"),
                        (12, 21),
                        0.54,
                    )
                    caption(
                        panel,
                        f"{j/200:4.2f} s     Distance {gap[j]:.3f} m     Torso error {err[j]:+.1f} deg",
                        (12, height + 54),
                        0.5,
                    )
                video.write(image)
    finally:
        video.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
