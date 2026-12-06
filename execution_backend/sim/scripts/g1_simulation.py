"""Physics-thread access to the G1 visitor simulation."""
from dataclasses import dataclass
import math
import time

import mujoco
import numpy as np
from gear_sonic.envs.env_utils.joint_utils import G1_ISAACLab_ORDER

from execution_backend.sim.scripts.connection import load_sim_settings
from execution_backend.sim.scripts.visitor import SimVisitor, VisitorPose


def read_joint_layout(workspace, scene=None):
    """Read the ordered G1 body joints and limits without starting the simulator."""
    if scene is None:
        scene = load_sim_settings(workspace)["scene"]
    model = mujoco.MjModel.from_xml_path(str(workspace / scene))
    indices = sorted(model.joint(name).id for name in G1_ISAACLab_ORDER)
    return [model.joint(index).name for index in indices], model.jnt_range[indices]


@dataclass
class G1State:
    physics_time_s: float
    qpos: np.ndarray
    joints: np.ndarray
    joint_velocities: np.ndarray
    root_pose: np.ndarray
    root_velocity: np.ndarray
    visitor: VisitorPose
    torso_yaw: float
    torso_position: np.ndarray
    torso_rotation: np.ndarray
    wrists: dict[str, np.ndarray]
    shoulders: dict[str, np.ndarray]
    lowcmd_q_rad: list[float] | None


class G1Simulation:
    """Own the G1 physics state and advance it on the trial thread."""

    def __init__(self, simulator, clip, control_hz):
        self.env = simulator.sim_env
        self.model = self.env.mj_model
        self.data = self.env.mj_data
        self.startup_check = None
        self.dt = simulator.sim_dt
        self.substeps = round(1 / (control_hz * self.dt))
        if not math.isclose(self.dt * self.substeps, 1 / control_hz):
            raise ValueError("Simulation timestep must divide the policy period")
        indices = self.env.body_joint_index
        self.names = [self.model.joint(int(i)).name for i in indices]
        self.limits = self.model.jnt_range[indices]
        self.positions = self.model.jnt_qposadr[indices]
        self.velocities = self.model.jnt_dofadr[indices]
        self.torso = self.data.body("torso_link")
        self.feet = {self.model.body(side + "_ankle_roll_link").id for side in ("left", "right")}
        self.floor = self.model.geom("floor").id
        self.visitor = SimVisitor(self.model, self.data)
        self.env.elastic_band.enable = False

        def first_row(name):
            return np.loadtxt(clip / name, delimiter=",", skiprows=1, max_rows=1)
        self.data.qpos[:3] = first_row("body_pos.csv")[:3]
        self.data.qpos[:2] = 0
        self.data.qpos[3:7] = first_row("body_quat.csv")[:4]
        order = [G1_ISAACLab_ORDER.index(name) for name in self.names]
        self.data.qpos[self.positions] = first_row("joint_pos.csv")[order]
        self.initial_qpos = self.data.qpos.copy()
        mujoco.mj_forward(self.model, self.data)

    def step(self, hold=False):
        if self.startup_check:
            self.startup_check()
        start = time.monotonic()
        self.env.sim_step()
        if hold:
            self.data.qpos[:] = self.initial_qpos
            self.data.qvel[:] = 0
            mujoco.mj_forward(self.model, self.data)
        elif (not np.isfinite(self.data.qpos).all() or self.data.qpos[2] < self.initial_qpos[2] - .25
              or self.torso.xmat[8] < math.cos(.80)):
            raise RuntimeError(f"Unstable simulated robot at {self.data.time:.3f}s")
        time.sleep(max(0.0, self.dt - (time.monotonic() - start)))

    def advance_for(self, seconds, hold=False):
        for _ in range(round(seconds / self.dt)):
            self.step(hold)

    def wait_for_standing(self):
        consecutive = 0
        for _ in range(round(12 / self.dt)):
            self.step()
            contact_bodies = set()
            for contact in self.data.contact:
                if self.floor in (contact.geom1, contact.geom2):
                    other = contact.geom2 if contact.geom1 == self.floor else contact.geom1
                    contact_bodies.add(self.model.geom_bodyid[other])
            stable = (self.feet <= contact_bodies and abs(self.data.qvel[2]) < .15
                      and self.torso.xmat[8] > math.cos(.22))
            consecutive = consecutive + 1 if stable else 0
            if consecutive * self.dt >= .5:
                print("Unsupported G1 standing on both feet", flush=True)
                return
        raise RuntimeError("G1 did not settle onto both feet")

    def advance_control_tick(self):
        """Advance one control interval using the configured physics timestep."""
        for _ in range(self.substeps):
            self.step()

    def read_state(self):
        """Snapshot integrated poses and measured state on the physics thread."""
        mujoco.mj_kinematics(self.model, self.data)
        low_cmd = self.env.unitree_bridge.low_cmd
        wrists = {}
        shoulders = {}
        for side in ("left", "right"):
            wrists[side] = self.data.body(side + "_wrist_yaw_link").xpos.copy()
            shoulders[side] = self.data.body(side + "_shoulder_pitch_link").xpos.copy()
        return G1State(
            physics_time_s=float(self.data.time),
            qpos=self.data.qpos.copy(),
            joints=self.data.qpos[self.positions],
            joint_velocities=self.data.qvel[self.velocities],
            root_pose=self.data.qpos[:7].copy(),
            root_velocity=self.data.qvel[:6].copy(),
            visitor=self.visitor.read_pose(),
            torso_yaw=math.atan2(self.torso.xmat[3], self.torso.xmat[0]),
            torso_position=self.torso.xpos.copy(),
            torso_rotation=self.torso.xmat.reshape(3, 3).copy(),
            wrists=wrists,
            shoulders=shoulders,
            lowcmd_q_rad=None if low_cmd is None else [motor.q for motor in low_cmd.motor_cmd[:29]],
        )
