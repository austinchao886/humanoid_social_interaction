"""Check the measured snapshot and control clock against an actual MuJoCo scene."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
from gear_sonic.envs.env_utils.joint_utils import G1_ISAACLab_ORDER

from execution_backend.sim.scripts.g1_simulation import G1Simulation


class G1SimulationTests(unittest.TestCase):
    def test_control_tick_and_snapshot_ownership(self):
        scene = Path(__file__).resolve().parents[1] / "scenes/g1_visitor.xml"
        model = mujoco.MjModel.from_xml_path(str(scene))
        data = mujoco.MjData(model)
        indices = sorted(model.joint(name).id for name in G1_ISAACLab_ORDER)
        env = SimpleNamespace(
            mj_model=model,
            mj_data=data,
            body_joint_index=indices,
            elastic_band=SimpleNamespace(enable=True),
            unitree_bridge=SimpleNamespace(low_cmd=None),
            sim_step=lambda: mujoco.mj_step(model, data),
        )
        simulator = SimpleNamespace(sim_env=env, sim_dt=model.opt.timestep)
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory)
            for name, row in [
                ("body_pos", [0, 0, 0.8]),
                ("body_quat", [1, 0, 0, 0]),
                ("joint_pos", [0] * 29),
            ]:
                np.savetxt(clip / (name + ".csv"), [row], delimiter=",", header="fixture")
            physics = G1Simulation(simulator, clip, control_hz=50)
        before = physics.read_state()
        physics.advance_control_tick()
        after = physics.read_state()

        self.assertAlmostEqual(after.physics_time_s - before.physics_time_s, 0.02)
        self.assertIsNone(before.lowcmd_q_rad)
        self.assertEqual(before.joints.shape, (29,))
        for value in [before.qpos, before.root_pose, before.wrists["right"]]:
            self.assertFalse(np.shares_memory(value, data.qpos))
            self.assertFalse(np.shares_memory(value, data.xpos))
        np.testing.assert_allclose(after.wrists["right"], data.body("right_wrist_yaw_link").xpos)
