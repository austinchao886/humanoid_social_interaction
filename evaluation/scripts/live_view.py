"""Render the latest measured poses off the physics thread."""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from common.scripts.config import read_yaml_config
from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene


def preview(folder, scene):
    close = CameraView([0., 0., 1.05], 165, -7, 2)
    wide = CameraView([1., 0., .8], 105, -14, 3.8)
    last = None
    with ReplayScene(scene).open_renderer(width=640, height=360) as renderer:
        while not (folder / "preview.stop").exists():
            time.sleep(.085)
            live = folder / "live.json"
            if not live.exists():
                continue
            state = json.loads(live.read_text())
            if state["time_s"] == last:
                continue
            last = state["time_s"]
            x, y, yaw = state["visitor"]
            renderer.set_pose(state["qpos"], (x, y, math.radians(yaw)))
            robot = np.array(state["robot"][:2])
            delta = np.array([x, y]) - robot
            wide.lookat[:2] = robot + delta / 2
            wide.distance = max(3.1, 1.6 + 1.2 * np.linalg.norm(delta))
            close.lookat[:2] = robot
            image = cv2.cvtColor(renderer.render(wide), cv2.COLOR_RGB2BGR)
            detail = cv2.resize(cv2.cvtColor(renderer.render(close), cv2.COLOR_RGB2BGR), (220, 124))
            image[5:129, 5:225] = detail
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                tmp = folder / "frame.tmp"
                tmp.write_bytes(encoded.tobytes())
                tmp.replace(folder / "frame.jpg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    settings = read_yaml_config(args.folder / "settings.yaml")
    preview(args.folder, settings["scene"])
