import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from evaluation.scripts.paired_start import PairedStart
from evaluation.scripts.retreat_timing import first_sustained, retreat_timing


class PairedStartTests(unittest.TestCase):
    def test_replay_matches_integrator_and_reuses_every_other_prediction(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        physics = SimpleNamespace(
            model=model, data=data, substeps=1, step=lambda: mujoco.mj_step(model, data)
        )
        policy = SimpleNamespace(
            warmup_ticks=0,
            history=[np.zeros(86)],
            plan=np.zeros((61, 32)),
            rates=np.zeros((61, 29)),
            last_pose=np.zeros(32),
            previous_visitor_xy=[0.0, 0.0],
            previous_time_s=0.0,
            frame=9,
            plan_start=0,
        )
        geometry = SimpleNamespace(origin=np.zeros(2), velocity=np.ones(2))

        def state():
            return SimpleNamespace(
                joints=data.qpos[:1],
                joint_velocities=data.qvel[:1],
                root_velocity=data.qvel,
                torso_yaw=0.0,
                lowcmd_q_rad=[],
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ckpt").write_bytes(b"test")
            output = root / "evaluation/outputs/test"
            output.mkdir(parents=True)
            settings = dict(
                scene="simple",
                checkpoint="ckpt",
                duration_s=2,
                pilot={"yield_response": {"test": True}},
                paired_start={"fork_tick": 10, "replan_ticks": 10},
            )
            recorded = PairedStart(physics, policy, settings, root, output)
            for _ in range(10):
                recorded.advance()
            recorded.verify(policy, state(), geometry)
            expected = data.qpos.copy()
            data.qpos[0] += 10.0
            settings["paired_start"].update(
                source="evaluation/outputs/test/prefix.npz", replan_ticks=20
            )
            replay = PairedStart(physics, policy, settings, root, output)
            for _ in range(10):
                data.qvel[0] += 1.0
                replay.advance()
            replay.verify(policy, state(), geometry)
            np.testing.assert_array_equal(data.qpos, expected)
            self.assertTrue(replay.allow_replan(0))
            self.assertFalse(replay.allow_replan(10))
            self.assertTrue(replay.allow_replan(20))
            self.assertFalse(replay.allow_replan(30))
            policy.last_pose[0] = 1.0
            with self.assertRaisesRegex(ValueError, "mismatch"):
                replay.verify(policy, state(), geometry)


class RetreatTimingTests(unittest.TestCase):
    def test_stationary_robot_never_reaches_retreat_onset(self):
        t = np.arange(0, 6, 0.005)
        visitor = 1.0 - 0.1 * np.clip(t - 1, 0, 3)
        trace = {
            "qpos": np.zeros((len(t), 3)),
            "visitor_xy_yaw": np.column_stack((visitor, 0 * t, 0 * t)),
            "time_s": t,
        }
        result, series = retreat_timing(trace, 1.0, 4.0)
        self.assertIsNone(result["onset_3cm_s"])
        self.assertIsNone(result["terminal_quiet_s"])
        self.assertAlmostEqual(result["final_gap_m"], 0.7)
        self.assertAlmostEqual(series[400, 3], 0.1)

    def test_sustained_crossing_ignores_short_sway(self):
        t = np.arange(80) / 50.0
        active = (t < 0.08) | ((t >= 0.6) & (t <= 1.1))
        self.assertAlmostEqual(first_sustained(t, active, 0.20), 0.6)
