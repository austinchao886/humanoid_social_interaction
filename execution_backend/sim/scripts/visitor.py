"""An evaluation visitor in MuJoCo world coordinates (+X forward, +Y left)."""

from dataclasses import dataclass
import math

import mujoco


@dataclass(frozen=True)
class VisitorPose:
    x_m: float
    y_m: float
    yaw_rad: float


class SimVisitor:
    """Read and update a visitor from the thread that owns the physics step."""

    def __init__(self, model, data):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "evaluation_visitor")
        if body_id < 0 or model.body_mocapid[body_id] < 0:
            raise ValueError("The scene needs a mocap body named evaluation_visitor")

        self.model = model
        self.data = data
        self.body_id = body_id
        self.mocap_id = model.body_mocapid[body_id]
        mujoco.mj_kinematics(model, data)

    def set_pose(self, *, x_m: float, y_m: float, yaw_rad: float) -> None:
        """Set an absolute world pose. Zero yaw faces +X, positive yaw turns left."""
        if not all(math.isfinite(value) for value in (x_m, y_m, yaw_rad)):
            raise ValueError("Visitor position and yaw must be finite")

        self.data.mocap_pos[self.mocap_id, :2] = (x_m, y_m)
        half_yaw = yaw_rad / 2
        self.data.mocap_quat[self.mocap_id] = (math.cos(half_yaw), 0, 0, math.sin(half_yaw))
        mujoco.mj_kinematics(self.model, self.data)

    def read_pose(self) -> VisitorPose:
        """Read the actual MuJoCo body pose, with yaw in [-pi, pi]."""
        x_m, y_m = self.data.xpos[self.body_id, :2]
        rotation = self.data.xmat[self.body_id].reshape(3, 3)
        yaw_rad = math.atan2(rotation[1, 0], rotation[0, 0])
        return VisitorPose(float(x_m), float(y_m), yaw_rad)
