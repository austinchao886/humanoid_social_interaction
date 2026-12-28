"""Render measured G1 and visitor poses without advancing the simulation."""
from contextlib import contextmanager
from dataclasses import dataclass

import mujoco
import numpy as np

from execution_backend.sim.scripts.simulator import resolve_scene
from execution_backend.sim.scripts.visitor import SimVisitor


@dataclass
class CameraView:
    lookat: list[float]
    azimuth: float
    elevation: float
    distance: float


class ReplayScene:
    def __init__(self, scene):
        self._model = mujoco.MjModel.from_xml_path(str(resolve_scene(scene)))

    @property
    def pose_size(self):
        return self._model.nq

    def joint_trajectory_to_qpos(self, root_poses, joint_names, joint_positions):
        """Fill unspecified joints with the scene defaults for every measured pose."""
        model = self._model
        addresses = [model.joint(str(name)).qposadr[0] for name in joint_names]
        qpos = np.tile(model.qpos0, (len(root_poses), 1))
        qpos[:, :7] = root_poses
        qpos[:, addresses] = joint_positions
        return qpos

    @contextmanager
    def open_renderer(self, *, width, height):
        model = self._model
        model.vis.global_.offwidth = width
        model.vis.global_.offheight = height
        model.site("com_marker").rgba[3] = 0
        with mujoco.Renderer(model, width=width, height=height) as renderer:
            yield SceneRenderer(model, renderer)


class SceneRenderer:
    def __init__(self, model, renderer):
        self._model = model
        self._renderer = renderer
        self._data = mujoco.MjData(model)
        self._visitor = SimVisitor(model, self._data)
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE

    def set_pose(self, qpos, visitor_xy_yaw_rad):
        self._data.qpos[:] = qpos
        x, y, yaw = visitor_xy_yaw_rad
        self._visitor.set_pose(x_m=x, y_m=y, yaw_rad=yaw)
        mujoco.mj_forward(self._model, self._data)

    def render(self, view):
        """Return an RGB image from the requested camera at the current pose."""
        self._camera.lookat[:] = view.lookat
        self._camera.azimuth = view.azimuth
        self._camera.elevation = view.elevation
        self._camera.distance = view.distance
        self._renderer.update_scene(self._data, camera=self._camera)
        return self._renderer.render()

    def body_pose(self, name):
        """Snapshot world position and rotation of a named body after set_pose()."""
        body = self._data.body(name)
        return body.xpos.copy(), body.xmat.reshape(3, 3).copy()
