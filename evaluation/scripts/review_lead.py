"""Render two synchronized perspectives of an executed MuJoCo lead trial."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from common.scripts.json_files import read_json
from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene


LABELS = {
    "depart": "Turn to route", "walk": "Lead", "stop": "Stop", "look_back": "Look back",
    "prepare": "Wait", "beckon": "Beckon", "recover": "Wait for visitor",
    "resume": "Turn to route", "arrive": "At exhibit",
}
FPS = 25


def frame_indices(times):
    if len(times) < 2 or times[0] != 0 or not np.allclose(np.diff(times), .005):
        raise ValueError("Expected uninterrupted 200 Hz simulation measurements")
    return range(0, len(times), 200 // FPS)


def compose(wide, close, phase, t, duration, gap):
    """RGB frames, with phase requests and measured longitudinal separation."""
    width = wide.shape[1] + close.shape[1]
    header = np.full((68, width, 3), (17, 29, 43), dtype=np.uint8)
    for x, label, color in [
        (26, "G1   /   LEAD TO EXHIBIT", (230, 238, 245)),
        (388, LABELS[phase], (83, 226, 189)),
        (923, f"Aisle gap   {gap:.2f} m", (194, 217, 234)),
        (1280, f"{t:04.1f}  /  {duration:04.1f} s", (230, 238, 245)),
    ]:
        cv2.putText(header, label, (x, 41), cv2.FONT_HERSHEY_SIMPLEX, .77, color, 2, cv2.LINE_AA)
    header[-4:, :round(width * t / duration)] = (83, 226, 189)
    return np.vstack([header, np.hstack([wide, close])])


def render(folder, output):
    if output.exists():
        raise FileExistsError(output)
    config = read_json(folder / "trial.json")["settings"]
    scene = ReplayScene(config["scene"])
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as data:
        times, poses, visitors, phases = (data[k] for k in ("time_s", "qpos", "visitor_xy_yaw", "phase"))
    indices = frame_indices(times)
    wide = CameraView([.52, 1.53, .63], 166, -30, 5.55)
    with scene.open_renderer(width=960, height=640) as renderer:
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1504, 708))
        if not writer.isOpened():
            raise RuntimeError("Cannot open lead review video")
        try:
            for i in indices:
                pose, visitor = poses[i], visitors[i]
                renderer.set_pose(pose, visitor)
                # Smooth only the camera. The robot and visitor always use the measured sample.
                center = poses[max(0, i - 40):i + 41, :2].mean(axis=0)
                close = CameraView([*center, .72], 140, -12, 2.25)
                rgb = compose(renderer.render(wide), renderer.render(close)[:, 208:752],
                              phases[i], times[i], times[-1], pose[1] - visitor[1])
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()
    render(args.trial, args.video)
