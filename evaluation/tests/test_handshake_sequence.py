from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from common.scripts.config import read_yaml_config
from common.scripts.json_files import write_json
from common.scripts.workspace import WORKSPACE_ROOT
from evaluation.scripts.handshake_capture import HandshakeCapture
from evaluation.scripts.handshake_sequence import HandshakeSequence
from evaluation.scripts.score_handshake import rise_latency
from evaluation.scripts.score_standing_hands import score as score_standing
from evaluation.scripts.inspect_trial import beckon_scores
from evaluation.scripts.standing_hand_collection import schedule
from motion_models.scripts.masked_inference import Reference


SCENARIO = WORKSPACE_ROOT / "evaluation/experiments/handshake_sequence_v1/scenario.yaml"


class WaveFixture:
    warmup_ticks = 175
    mx = np.zeros(86, np.float32)
    latest_observation = np.arange(86, dtype=np.float32)

    def __init__(self):
        self.calls = 0

    def warmup(self, tick, root, joints):
        return Reference(np.zeros(32), np.zeros(29), 0, None, None)

    def step(self, *, skill, **state):
        assert skill == "wave_greet"
        cursor = self.calls + self.warmup_ticks
        self.calls += 1
        plan = np.full((63, 32), .12)
        return Reference(plan[2], np.zeros(29), cursor-2, plan, np.zeros((63, 29)))


class HandshakeTests(unittest.TestCase):
    def test_bilateral_beckon_scores_separate_full_cycles_from_a_constant_wrist(self):
        times = np.arange(320) / 50
        left = .06 * np.cos(2 * np.pi * times / 1.5)

        measured = beckon_scores(times, left, 2 * left)
        still = beckon_scores(times, np.zeros_like(left), left)
        self.assertEqual(measured["complete_cycles"], 3)
        self.assertAlmostEqual(measured["period_s"], 1.5, delta=.02)
        self.assertAlmostEqual(measured["correlation"], 1.)
        self.assertAlmostEqual(measured["right_sweep_cm"], 24., delta=.05)
        self.assertIsNone(still["correlation"])

    def test_gestures_can_interrupt_offer_in_either_direction(self):
        seen = set()
        for number in (0, 10):
            commands, _ = schedule(number, gesture_switches=True)
            names = [row["skill"] for row in commands]
            edges = list(zip(names, names[1:]))
            self.assertTrue(all(a == "offer_handshake" for a, b in edges if b == "retract_hand"))
            seen.update(edges)

        for gesture in ("wave_greet", "beckon"):
            self.assertIn((gesture, "offer_handshake"), seen)
            self.assertIn(("offer_handshake", gesture), seen)

    def test_raised_entry_capture_repeats_wave_to_offer_at_varied_times(self):
        spans = set()
        for seed in range(12):
            commands, duration = schedule(seed, raised=True)
            times = [row["time_s"] for row in commands] + [duration]
            names = [row["skill"] for row in commands]
            offers = [i for i, name in enumerate(names) if name == "offer_handshake"]

            self.assertEqual(len(offers), 2)
            self.assertTrue(all(names[i-1] == "wave_greet" for i in offers))
            self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
            spans.update(round(times[i+1] - times[i], 2) for i in offers)

        self.assertGreater(len(spans), 5)

    def test_rise_latency_counts_from_command_and_requires_five_consecutive_samples(self):
        time = 3.4 + np.arange(10) / 50
        height = np.array([0, .06, .06, 0, .05, .05, .05, .05, .05, 0])
        self.assertAlmostEqual(rise_latency(time, height, 0), .08)
        self.assertIsNone(rise_latency(time, height * .5, 0))

    def test_demo_handoff_clock_and_source_of_each_tick(self):
        config = read_yaml_config(SCENARIO)
        demo = config["handshake_demo"]
        with (WORKSPACE_ROOT / demo["trajectory"]).open() as f:
            arm_names = f.readline().strip().split(",")[1:]
        names = [str(i) for i in range(22)] + arm_names
        wave = WaveFixture()
        policy = HandshakeSequence(wave, names, demo)
        root = np.array([0, 0, 0.8, 1, 0, 0, 0])
        inputs = dict(joints=np.zeros(29), joint_velocities=np.zeros(29), root_pose=root,
                      root_velocity=np.zeros(6), visitor_xy=np.array([.95, 0]), torso_yaw=0)
        policy.warmup(0, root, inputs["joints"])
        last_plan = None
        previous_skill = None
        for i in range(round(config["duration_s"] * 50)):
            sec = i / 50
            skill = next(e["skill"] for e in reversed(config["skills"]) if sec >= e["time_s"])
            ref = policy.step(skill=skill, observation_time_s=sec, **inputs)
            if i % 10 == 0:
                if previous_skill is not None and previous_skill != skill:
                    offset = i + wave.warmup_ticks - last_plan.start_frame
                    np.testing.assert_allclose(ref.pose, last_plan.future_pose[offset])
                last_plan = ref
            offset = i + wave.warmup_ticks - last_plan.start_frame
            np.testing.assert_allclose(ref.pose, last_plan.future_pose[offset])
            if skill == "wave_greet":
                np.testing.assert_array_equal(policy.observation, wave.latest_observation)
            else:
                np.testing.assert_allclose(policy.observation[67:69], [.95, 0])
            if i == 550:
                self.assertLess(ref.pose[22], -.60)
            previous_skill = skill
        self.assertEqual(wave.calls, 400)
        self.assertIsNone(policy.wave_observation)
        np.testing.assert_array_equal(ref.pose, np.zeros(32))

    def test_standing_score_uses_executed_goodbye_motion_and_neutral_return(self):
        settings = read_yaml_config(WORKSPACE_ROOT / "evaluation/experiments/wave_goodbye_v1/left.yaml")
        times = np.arange(850) / 50
        waving = (times >= 3.4) & (times < 12.4)
        skills = np.where(waving, "wave_goodbye", "wait_neutral")
        right = np.zeros((len(times), 3))
        right[waving, 1] = .12 * np.sin(2 * np.pi * (times[waving] - times[waving][0]))
        right[waving, 2] = .4
        torso = np.where(waving, np.deg2rad(10.), 0.)
        visitor = np.tile([1., 0., np.pi], (len(times), 1))
        targets = np.zeros((len(times), 32))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_json(folder / "trial.json", {"settings": settings})
            np.savez(folder / "synchronized.npz", time_s=times, skill=skills, target32=targets,
                     response32=targets, visitor_contact=np.zeros(len(times)))
            np.savez(folder / "executed_trajectory.npz", accepted_skill=skills, qpos=targets,
                     visitor_xy_yaw=visitor, torso_yaw=torso, both_feet_supported=np.ones(len(times)),
                     right_wrist_xyz_torso_m=right, left_wrist_xyz_torso_m=np.zeros_like(right),
                     right_wrist_height_above_shoulder_m=right[:, 2] - .4)

            _, wave, neutral = score_standing(folder)["segments"]

        self.assertEqual(wave["skill"], "wave_goodbye")
        self.assertEqual(wave["wave"]["complete_cycles"], 8)
        self.assertAlmostEqual(wave["peak_facing_error_deg"], 10.)
        self.assertAlmostEqual(wave["mean_facing_error_deg"], 10.)
        self.assertEqual(neutral["previous_skill"], "wave_goodbye")
        self.assertEqual(neutral["both_wrists_settled_within_3cm_s"], 0.)

    def test_same_clock_joins_publication_to_measured_response_and_rejects_a_gap(self):
        capture = HandshakeCapture()
        state = SimpleNamespace(joints=np.ones(29), joint_velocities=np.zeros(29), physics_time_s=5.,
                                root_pose=np.array([0, 0, .8, 1, 0, 0, 0]), root_velocity=np.zeros(6),
                                visitor=SimpleNamespace(x_m=.95, y_m=0, yaw_rad=0))
        window = dict(first_frame=175, joint_pos_rad=np.tile(np.arange(3)[:, None], (1, 29)),
                      joint_vel_rad_s=np.zeros((3, 29)), root_quat_wxyz=np.tile([1, 0, 0, 0], (3, 1)))
        with TemporaryDirectory() as tmp:
            for i, skill in enumerate(("wait_neutral", "wave_goodbye")):
                capture.command(i, skill, np.zeros(86), 175+i, state, window if i == 0 else None)
                state.physics_time_s += .02
                capture.response(state, False)
            capture.save(Path(tmp), list(map(str, range(29))))
            with np.load(Path(tmp) / "synchronized.npz") as data:
                np.testing.assert_array_equal(data["wave_model_active"], [False, True])
                np.testing.assert_array_equal(data["target32"][:, 0], [0, 1])
                np.testing.assert_allclose(data["measured32"][1], data["response32"][0])
            capture.rows["response_physics_time_s"][0] += .02
            with self.assertRaisesRegex(ValueError, "alignment"):
                capture.save(Path(tmp), [])
