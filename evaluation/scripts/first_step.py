"""Score the first unassisted step of a yielding route on a measured physics trace."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from execution_backend.sim.scripts.simulator import resolve_scene
from execution_backend.sim.scripts.visitor import SimVisitor


def first_step(trace, route, settings, scene):
    spec = settings[route]
    start, end = spec["window_s"]
    t = trace["time_s"]
    visitor = trace["visitor_xy_yaw"]
    robot = trace["qpos"]
    if t[-1] < end:
        return {"passed": False, "reason": "Incomplete first-step interval"}
    course = visitor[np.searchsorted(t, end), :2] - visitor[0, :2]
    if np.linalg.norm(course) < 0.01:
        return {"passed": False, "reason": "Visitor did not approach"}
    course /= np.linalg.norm(course)
    axis = course if route == "retreat_stop" else np.array([course[1], -course[0]]) * spec["side"]
    hold = t < settings["hold_end_s"]
    hold_drift = float(np.linalg.norm(robot[hold, :2] - robot[0, :2], axis=1).max())
    start_i = np.searchsorted(t, start)
    end_i = np.searchsorted(t, end, side="right")
    model = mujoco.MjModel.from_xml_path(str(resolve_scene(scene)))
    data = mujoco.MjData(model)
    proxy = SimVisitor(model, data)
    floor = model.geom("floor").id
    feet = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    planted = [None, None]
    airborne = [None, None]
    touchdowns = []
    max_pelvis = 0.0
    for i in range(max(0, start_i - 25), end_i):
        if trace["contact"][i]:
            break
        data.qpos[:] = robot[i]
        proxy.set_pose(x_m=visitor[i, 0], y_m=visitor[i, 1], yaw_rad=visitor[i, 2])
        mujoco.mj_forward(model, data)
        grounded = set()
        for contact in data.contact:
            if floor in (contact.geom1, contact.geom2):
                other = contact.geom2 if contact.geom1 == floor else contact.geom1
                grounded.add(model.geom_bodyid[other])
        for j, body in enumerate(feet):
            position = data.xpos[body, :2] @ axis
            if body in grounded:
                if (
                    airborne[j] is not None
                    and planted[j] is not None
                    and t[i] - airborne[j] >= 0.04
                    and i >= start_i
                ):
                    touchdowns.append(float(position - planted[j]))
                planted[j] = position
                airborne[j] = None
            elif airborne[j] is None:
                airborne[j] = t[i]
        if i >= start_i:
            max_pelvis = max(max_pelvis, float((robot[i, :2] - robot[start_i, :2]) @ axis))
    best_foot = max(touchdowns, default=0.0)
    contact_free = not bool(np.any(trace["contact"][:end_i]))
    return dict(
        passed=bool(
            contact_free
            and hold_drift <= settings["hold_max_drift_m"]
            and max_pelvis >= spec["pelvis_m"]
            and best_foot >= 0.03
        ),
        initial_hold_drift_m=hold_drift,
        max_directed_pelvis_m=max_pelvis,
        max_directed_foot_landing_m=best_foot,
        contact_free=contact_free,
        window_s=[start, end],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route")
    p.add_argument("trace", type=Path)
    p.add_argument("--config", type=Path, default=Path("evaluation/config/config.yaml"))
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    with np.load(args.trace) as trace:
        print(json.dumps(first_step(trace, args.route, cfg["first_step"], cfg["scene"])))
