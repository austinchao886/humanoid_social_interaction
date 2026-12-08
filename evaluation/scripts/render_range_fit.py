"""Synchronized measured replay for both checkpoints on the held-out 6 m pair."""

import sys
from pathlib import Path
import math
import numpy as np
import cv2
from execution_backend.sim.scripts.scene_renderer import ReplayScene, CameraView
from evaluation.scripts.render_trial import caption
from evaluation.scripts.assess_daily_approach import trial_for

def main(out):
    held = out.parent / "approach_ranges_v1_heldout"
    panels = []
    for row, policy in enumerate(("Step 1200", "Range fit")):
        for col, (motion, name) in enumerate(
            (("static", "Stationary"), ("mutual", "Incoming"))
        ):
            p = (
                out / "baseline" / (motion + "_anchor.npz")
                if not row
                else trial_for(held, motion + "_2") / "pilot_trajectory.npz"
            )
            with np.load(p) as z:
                q = z["qpos"]
                v = z["visitor_xy_yaw"]
                t = z["time_s"]
                yaw = z["torso_yaw"]
            delta = v[:, :2] - q[:, :2]
            gap = np.linalg.norm(delta, axis=1)
            theta = np.arctan2(delta[:, 1], delta[:, 0]) - yaw
            angle = np.rad2deg(np.arctan2(np.sin(theta), np.cos(theta)))
            centre = (q[0, :2] + v[0, :2]) / 2
            azi = math.degrees(math.atan2(delta[0, 1], delta[0, 0])) + 80
            cam = CameraView([*centre, 0.66], azi, -21, 7.0)
            panels.append((q, v, t, gap, angle, cam, policy + " / " + name))
    w, h = 560, 272
    movie = cv2.VideoWriter(
        str(out / "comparison.capture.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        25,
        (2 * w, 2 * (h + 64)),
    )
    assert movie.isOpened()
    try:
        with ReplayScene("execution_backend/sim/scenes/g1_visitor.xml").open_renderer(
            width=w, height=h
        ) as scene:
            for i in range(0, max(len(z[2]) for z in panels), 32):
                frame = np.full((2 * (h + 64), 2 * w, 3), 31, np.uint8)
                for n, (q, v, t, gap, angle, cam, title) in enumerate(panels):
                    j = min(i, len(t) - 1)
                    y = (n // 2) * (h + 64)
                    x = (n % 2) * w
                    crop = frame[y : y + h + 64, x : x + w]
                    scene.set_pose(q[j], v[j])
                    crop[28 : 28 + h] = cv2.cvtColor(scene.render(cam), cv2.COLOR_RGB2BGR)
                    caption(crop, title + " / 6 m / 4x", (12, 20), 0.55)
                    caption(
                        crop,
                        f"{t[j]:5.1f} s    Gap {gap[j]:.2f} m    Torso error {angle[j]:+.1f} deg",
                        (12, h + 52),
                        0.52,
                    )
                movie.write(frame)
    finally:
        movie.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
