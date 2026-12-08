"""Render a verified teacher intervention beside a fully autonomous stationary approach."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import cv2
import numpy as np

from evaluation.scripts.render_trial import caption
from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.summary.read_text())
    (teacher,) = [r for r in rows if r["variant"] == "teacher" and r["trial"] == args.capture.name]
    (candidate,) = [r for r in rows if r["variant"] != "teacher" and r["trial"] == args.trial.name]
    scene = json.loads((args.trial / "trial.json").read_text())["settings"]["scene"]
    if args.output.exists():
        raise FileExistsError(args.output)
    with ExitStack() as stack:
        teacher_trace = stack.enter_context(np.load(args.capture / "physics.npz"))
        model_trace = stack.enter_context(np.load(args.trial / "pilot_trajectory.npz"))
        panels = [(teacher_trace, teacher), (model_trace, candidate)]
        np.testing.assert_allclose(
            teacher_trace["time_s"], model_trace["time_s"], atol=1e-7, rtol=0
        )
        camera = CameraView([1.0, 0, 0.74], 104, -16, 3.8)
        renderer = stack.enter_context(ReplayScene(scene).open_renderer(width=640, height=390))
        fps = 25
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 500)
        )
        if not writer.isOpened():
            raise RuntimeError("Could not open the comparison video")
        stack.callback(writer.release)
        for frame in range(round((teacher_trace["time_s"][-1] + 0.005) * fps)):
            seconds = frame / fps
            image = np.full((500, 1280, 3), (34, 31, 27), dtype=np.uint8)
            for col, (trace, row) in enumerate(panels):
                i = min(len(trace["time_s"]) - 1, int(round(seconds * 200)))
                pose = trace["qpos"][i]
                visitor = trace["visitor_xy_yaw"][i]
                renderer.set_pose(pose, visitor)
                panel = image[:, col * 640 : (col + 1) * 640]
                panel[47:437] = cv2.cvtColor(renderer.render(camera), cv2.COLOR_RGB2BGR)
                if col == 0:
                    owner = "Parent model" if seconds < teacher["switch_s"] else "Native Teacher"
                    title = f"Demonstration  /  {owner}"
                else:
                    title = f"Autonomous  /  {row['variant']} checkpoint, run {row['repeat']}"
                caption(panel, title, (18, 30), 0.72)
                delta = visitor[:2] - pose[:2]
                angle = np.arctan2(delta[1], delta[0]) - trace["torso_yaw"][i]
                facing = abs(np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle))))
                caption(
                    panel,
                    f"{seconds:05.2f} s     Distance {np.linalg.norm(delta):.2f} m     Facing error {facing:.1f} deg",
                    (18, 463),
                    0.63,
                )
                streak = max(
                    (e["streak"] for e in row["events"] if e["time_s"] <= seconds), default=0
                )
                caption(panel, f"Longest forward step sequence: {streak}", (18, 488), 0.52)
            writer.write(image)


if __name__ == "__main__":
    main()
