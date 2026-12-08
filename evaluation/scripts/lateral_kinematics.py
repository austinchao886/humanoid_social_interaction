"""Project FK motion onto the visitor lane using the same observed support points for every pose."""

import mujoco
import numpy as np
from execution_backend.sim.scripts.simulator import resolve_scene


class SupportKinematics:
    def __init__(self, scene, names):
        self.model = mujoco.MjModel.from_xml_path(str(resolve_scene(scene)))
        self.data = mujoco.MjData(self.model)
        self.feet = [self.model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.floor = self.model.geom("floor").id
        self.address = [self.model.joint(str(name)).qposadr[0] for name in names]

    def supports(self, measured):
        """Use mid-interval floor contacts. Average contact points on each supporting foot."""
        points = np.zeros((len(measured), 2, 3))
        weights = np.zeros((len(measured), 2))
        for i, q in enumerate(measured):
            self.data.qpos[:] = q
            mujoco.mj_forward(self.model, self.data)
            for c in self.data.contact:
                if self.floor not in (c.geom1, c.geom2) or c.efc_address < 0:
                    continue
                geom = c.geom2 if c.geom1 == self.floor else c.geom1
                body = self.model.geom_bodyid[geom]
                if body in self.feet:
                    j = self.feet.index(body)
                    matrix = self.data.xmat[body].reshape(3, 3)
                    points[i, j] += matrix.T @ (c.pos - self.data.xpos[body])
                    weights[i, j] += 1
        points /= np.maximum(1, weights[:, :, None])
        weights = (weights > 0).astype(float)
        weights /= np.maximum(1, weights.sum(axis=1, keepdims=True))
        return points, weights

    def positions(self, joints, quats, points, axis):
        """Lateral coordinates of both contact points relative to the pelvis at the given pose."""
        result = np.empty((len(joints), 2))
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[:3] = 0
        for i, (q, quat, local_points) in enumerate(zip(joints, quats, points)):
            self.data.qpos[self.address] = q
            self.data.qpos[3:7] = quat
            mujoco.mj_kinematics(self.model, self.data)
            relative = self.data.xpos[self.feet] + np.einsum(
                "fij,fj->fi", self.data.xmat[self.feet].reshape(2, 3, 3), local_points
            )
            result[i] = relative[:, :2] @ axis
        return result

    def increments(self, joints, quats, points, weights, axis):
        start, end = [self.positions(q, quat, points, axis) for q, quat in zip(joints, quats)]
        # A planted point moving right relative to the pelvis implies a leftward pelvis displacement.
        return -((end - start) * weights).sum(axis=1)
