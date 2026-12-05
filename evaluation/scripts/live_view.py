"""Render the latest measured poses off the physics thread."""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from evaluation.scripts.render_trial import ROOT, camera
from execution_backend.sim.scripts.visitor import SimVisitor


def preview(folder, scene):
    model = mujoco.MjModel.from_xml_path(str(ROOT / scene))
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 360
    model.site("com_marker").rgba[3] = 0
    data = mujoco.MjData(model)
    actor = SimVisitor(model, data)
    close = camera([0., 0., 1.05], 165, -7, 2)
    wide = camera([1., 0., .8], 105, -14, 3.8)
    last = None
    with mujoco.Renderer(model, width=640, height=360) as renderer:
        while not (folder / "preview.stop").exists():
            time.sleep(.085)
            live = folder / "live.json"
            if not live.exists():
                continue
            state = json.loads(live.read_text())
            if state["time_s"] == last:
                continue
            last = state["time_s"]
            data.qpos[:] = state["qpos"]
            x, y, yaw = state["visitor"]
            actor.set_pose(x_m=x, y_m=y, yaw_rad=math.radians(yaw))
            mujoco.mj_forward(model, data)
            robot = np.array(state["robot"][:2])
            delta = np.array([x, y]) - robot
            wide.lookat[:2] = robot + delta / 2
            wide.distance = max(3.1, 1.6 + 1.2 * np.linalg.norm(delta))
            close.lookat[:2] = robot
            renderer.update_scene(data, camera=wide)
            image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            renderer.update_scene(data, camera=close)
            detail = cv2.resize(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR), (220, 124))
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
    import yaml
    settings = yaml.safe_load((args.folder / "settings.yaml").read_text())
    preview(args.folder, settings["scene"])
