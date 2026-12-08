"""Render matched current/model left-yield rollouts from measured physics poses."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from evaluation.scripts.assess_pelvis_yaw import read, trial_dir, wrap
from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene


def text(image, label, xy, scale=0.63, color=(240, 244, 245)):
    cv2.putText(image, label, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def arrow(image, origin, angle, color):
    direction = np.array([np.cos(angle), -np.sin(angle)])
    tip = tuple(np.rint(np.asarray(origin) + 26 * direction).astype(int))
    cv2.arrowedLine(image, origin, tip, color, 2, cv2.LINE_AA, tipLength=0.3)


def render(folder, repeat, *, cache_resend=False, cached_heading=False, compare_starts=False):
    modes = ("resend", "fresh") if cache_resend else ("current", "model")
    titles = ("Resend cached motion", "New plans only") if cache_resend else ("Current output", "Model pelvis yaw")
    if cached_heading:
        modes = ("reset", "keep")
        titles = ("Reset heading on cache", "Keep heading on cache")
    comparison_view = cache_resend or cached_heading or compare_starts
    size = (1280, 546)
    writer = cv2.VideoWriter(
        str(folder / f"repeat_{repeat}.capture.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, size
    )
    if not writer.isOpened():
        raise OSError("Cannot open comparison capture")
    try:
        origins = {"A": "0.99 m / +6 deg", "B": "1.02 m / -8 deg"}
        if compare_starts:
            sections = [[("keep", g, f"Start {g}  |  {origins[g]}") for g in origins]]
        else:
            sections = [[(mode, g, title) for mode, title in zip(modes, titles)] for g in origins]
        for panels in sections:
            with ExitStack() as stack:
                data = []
                renderers = []
                for mode, g, _ in panels:
                    trial = trial_dir(folder, mode, g, repeat)
                    data.append(stack.enter_context(np.load(trial / "pilot_trajectory.npz")))
                    scene = ReplayScene(read(trial / "trial.json")["settings"]["scene"])
                    renderers.append(
                        stack.enter_context(scene.open_renderer(width=640, height=414))
                    )
                np.testing.assert_allclose(data[0]["time_s"], data[1]["time_s"], rtol=0, atol=1e-7)
                # Load compressed arrays once before the frame loop.
                data = [dict(x) for x in data]
                axes = []
                for bundle in data:
                    course = bundle["visitor_xy_yaw"][-1, :2] - bundle["visitor_xy_yaw"][0, :2]
                    ax = np.array([course[1], -course[0]])
                    axes.append(ax / np.linalg.norm(ax))
                for t in np.arange(0, 16.5, 1 / 25):
                    canvas = np.full((size[1], size[0], 3), (37, 30, 25), np.uint8)
                    for j, (bundle, renderer) in enumerate(zip(data, renderers)):
                        idx = np.searchsorted(bundle["time_s"], t + 1e-8, side="right") - 1
                        q = bundle["qpos"][idx]
                        visitor = bundle["visitor_xy_yaw"][idx]
                        delta = visitor[:2] - q[:2]
                        mid = (visitor[:2] + q[:2]) / 2
                        elevation = -55 if comparison_view else -24
                        view = CameraView(
                            [*mid, 0.83], 112, elevation, 3.05 + 0.57 * np.linalg.norm(delta)
                        )
                        renderer.set_pose(q, visitor)
                        x = j * 640
                        canvas[45:459, x : x + 640] = cv2.cvtColor(
                            renderer.render(view), cv2.COLOR_RGB2BGR
                        )
                        _, g, title = panels[j]
                        text(canvas, title, (x + 16, 30), 0.8)
                        bearing = np.arctan2(delta[1], delta[0])
                        torso = bundle["torso_yaw"][idx]
                        angle = np.degrees(abs(wrap(bearing - torso)))
                        shift = (q[:2] - bundle["qpos"][0, :2]) @ axes[j]
                        caption = (f"Time {t:05.2f} s    Lateral shift {shift:+.2f} m" if compare_starts
                                   else f"Start {g}   {origins[g]}    |    {t:05.2f} s")
                        text(canvas, caption, (x + 16, 485))
                        text(
                            canvas,
                            f"Gap {np.linalg.norm(delta):.2f} m    Facing error {angle:.1f} deg",
                            (x + 16, 510),
                        )
                        text(canvas, "Torso", (x + 16, 535), 0.50, (119, 213, 131))
                        text(canvas, "Visitor bearing", (x + 76, 535), 0.50, (78, 189, 255))
                        center = (x + 598, 502)
                        cv2.circle(canvas, center, 30, (102, 102, 102), 1, cv2.LINE_AA)
                        arrow(canvas, center, bearing, (78, 189, 255))
                        arrow(canvas, center, torso, (119, 213, 131))
                        if bundle["contact"][idx]:
                            text(canvas, "CONTACT", (x + 544, 30) if comparison_view else (x + 460, 485), 0.63, (105, 105, 255))
                    writer.write(canvas)
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("repeat", type=int, choices=(1, 2))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cache-resend", action="store_true")
    modes.add_argument("--cached-heading", action="store_true")
    modes.add_argument("--compare-starts", action="store_true")
    args = parser.parse_args()
    render(args.directory, args.repeat, cache_resend=args.cache_resend, cached_heading=args.cached_heading, compare_starts=args.compare_starts)
