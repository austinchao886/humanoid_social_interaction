"""Measure successive forward foot landings on a recorded 200 Hz MuJoCo trajectory."""

import mujoco
import numpy as np

from execution_backend.sim.scripts.simulator import resolve_scene


def forward_landings(trace, scene):
    model = mujoco.MjModel.from_xml_path(str(resolve_scene(scene)))
    data = mujoco.MjData(model)
    floor = model.geom("floor").id
    feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    t = trace["time_s"]
    pos = trace["qpos"]
    axis = trace["visitor_xy_yaw"][0, :2] - pos[0, :2]
    axis /= np.linalg.norm(axis)
    events = []
    last_support = [None, None]
    lift = [None, None]
    longest = 0
    streak = 0
    previous = None
    for time, pose, contact in zip(t, pos, trace["contact"]):
        if contact:
            break
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        grounded = set()
        for pair in data.contact:
            if floor in (pair.geom1, pair.geom2):
                other = pair.geom2 if pair.geom1 == floor else pair.geom1
                grounded.add(model.geom_bodyid[other])
        for index, body in enumerate(feet):
            if body not in grounded:
                if lift[index] is None:
                    lift[index] = time
                continue
            position = float(data.xpos[body, :2] @ axis)
            if (
                lift[index] is not None
                and last_support[index] is not None
                and time - lift[index] >= 0.04
            ):
                advance = position - last_support[index]
                if advance >= 0.03:
                    follows = (
                        previous is not None and previous[0] != index and time - previous[1] <= 2.0
                    )
                    streak = streak + 1 if follows else 1
                    previous = index, time
                else:
                    streak = 0
                    previous = None
                longest = max(longest, streak)
                events.append(
                    dict(
                        time_s=float(time),
                        side=("left", "right")[index],
                        forward_m=advance,
                        airborne_s=float(time - lift[index]),
                        streak=streak,
                    )
                )
            last_support[index] = position
            lift[index] = None
    return dict(
        longest_alternating_steps=longest,
        forward_touchdowns=sum(e["forward_m"] >= 0.03 for e in events),
        events=events,
    )
