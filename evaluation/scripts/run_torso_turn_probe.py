"""Reconstruct the step-1200 learner prefix, then measure a native torso-facing handover."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import math
from pathlib import Path

import msgpack
import mujoco
import numpy as np
import yaml
import zmq

from data_collection.scripts.approach_route import TurnFirst
from data_collection.scripts.collect_approach import command
from data_collection.scripts.near_visitor_teacher import HandoverFrame
from evaluation.scripts.assess_daily_approach import trial_for
from execution_backend.sim.scripts.g1_simulation import G1Simulation
from execution_backend.sim.scripts.simulator import create_simulator, prepare_sim_config
from motion_models.scripts.masked_flow import pelvis_angles
from motion_models.scripts.masked_inference import MaskedReferencePolicy
from robot_control.sonic.scripts.config import load_configuration
from robot_control.sonic.scripts.sim_session import open_sim_session

CHECKPOINT = Path("motion_models/outputs/approach_terminal_v1/final.pt")
DIGEST = "c06fd4209b580e5a5c53c685693da894d0b1c5059b9a757f994f7adc48cbab61"
FORK_TICK = 600
HZ = 50


def replay_prefix(physics, tracker, telemetry, trial):
    policy = MaskedReferencePolicy(
        CHECKPOINT, physics.names, physics.limits, "approach_visitor"
    )
    policy.direct_model_yaw = True
    for tick in range(policy.warmup_ticks):
        state = physics.read_state()
        reference = policy.warmup(tick, state.root_pose, state.joints)
        window = reference.trajectory_window(physics.names)
        if window is not None:
            tracker.send_reference(window)
        for _ in range(physics.substeps):
            physics.step()

    with np.load(trial / "pilot_trajectory.npz") as trace:
        poses = trace["qpos"]
        visitors = trace["visitor_xy_yaw"]
        torsos = trace["torso_yaw"]
    with np.load(trial / "yaw_trace.npz") as trace:
        original_yaw = trace["raw_yaw"]
    with np.load(trial / "motion_signals.npz") as trace:
        original_joints = trace["tick_reference"]

    class VerifyForecast:
        def prediction(self, tick, anchor, knots, forecast):
            if tick >= 100:
                np.testing.assert_allclose(
                    forecast, original_yaw[tick // 20], rtol=0, atol=1e-6
                )

    policy.yaw_trace = VerifyForecast()
    assert physics.substeps == 4
    velocities = np.empty((FORK_TICK * 4 + 1, physics.model.nv))
    for index, velocity in enumerate(velocities):
        mujoco.mj_differentiatePos(
            physics.model,
            velocity,
            0.005,
            poses[max(0, index - 1)],
            poses[max(1, index)],
        )

    def restore(index):
        physics.data.qpos[:] = poses[index]
        physics.data.qvel[:] = velocities[index]
        mujoco.mj_forward(physics.model, physics.data)

    for tick in range(FORK_TICK):
        index = 4 * tick
        restore(index)
        reference = policy.step(
            skill="approach_visitor",
            joints=poses[index, physics.positions],
            joint_velocities=velocities[index, physics.velocities],
            root_pose=poses[index, :7],
            root_velocity=velocities[index, :6],
            visitor_xy=visitors[index, :2],
            torso_yaw=torsos[index],
            observation_time_s=tick / HZ,
            allow_replan=tick % 20 == 0,
        )
        if tick >= 100:
            np.testing.assert_allclose(
                reference.pose[:29], original_joints[tick], rtol=0, atol=1e-6
            )
        window = reference.trajectory_window(physics.names)
        if window is not None:
            tracker.send_reference(window)
        for substep in range(4):
            if substep:
                restore(index + substep)
            physics.step()
        while telemetry.poll(0):
            telemetry.recv()
    restore(FORK_TICK * 4)
    np.testing.assert_array_equal(physics.read_state().qpos, poses[FORK_TICK * 4])


def measure(out, config, physics, tracker, telemetry):
    initial = physics.read_state()
    initial_pelvis = pelvis_angles(initial.root_pose[3:7])[2]
    bearing = initial.torso_yaw + math.radians(config["bearing_deg"])
    visitor = initial.root_pose[:2] + config["initial_distance_m"] * np.array(
        [math.cos(bearing), math.sin(bearing)]
    )
    teacher = HandoverFrame(initial_pelvis)
    turn = TurnFirst(config, HZ)
    velocity = initial.root_velocity[:2].copy()
    walking = False
    rows = defaultdict(list)
    packets = defaultdict(list)
    visitor_geom = physics.model.geom("evaluation_visitor_proxy").id
    for tick in range(round(HZ * config["duration_s"])):
        physics.visitor.set_pose(x_m=visitor[0], y_m=visitor[1], yaw_rad=0)
        state = physics.read_state()
        velocity += (1 - math.exp(-1 / HZ / config["velocity_filter_s"])) * (
            state.root_velocity[:2] - velocity
        )
        normal = command(state, visitor, np.zeros(2), velocity, walking, config)
        nav = turn.command(state, visitor, np.zeros(2), velocity, normal)
        mode, move, face, speed = nav
        if config["teacher_variant"] == "frame":
            mode, move, face, speed = teacher.command(*nav)
        elif config["teacher_variant"] == "paced":
            mode, move, face, speed = teacher.near_turn(
                tick, HZ, state.torso_yaw, visitor - state.root_pose[:2]
            )
        if tick < 8:
            tracker.request_planner()
        tracker.send_planner_command(mode, move, face, speed)
        walking = bool(mode)
        for sub in range(physics.substeps):
            measured = physics.read_state()
            sample = dict(
                time_s=(4 * tick + sub) / 200,
                qpos=measured.qpos,
                joints=measured.joints,
                torso_yaw=measured.torso_yaw,
                root_vel=measured.root_velocity,
                dq=measured.joint_velocities,
                visitor=visitor,
                contact=any(
                    visitor_geom in (c.geom1, c.geom2) for c in physics.data.contact
                ),
                mode=mode,
                move_xy=np.array(move[:2]),
                speed=speed,
                command_yaw=math.atan2(face[1], face[0]),
            )
            for key, value in sample.items():
                rows[key].append(value)
            physics.step()
        while telemetry.poll(0):
            packet = msgpack.unpackb(telemetry.recv()[len(b"g1_debug") :], raw=False)
            for key in ("index", "body_q_measured", "base_quat_target"):
                packets[key].append(packet[key])
    np.testing.assert_array_equal(rows["qpos"][0], initial.qpos)
    np.savez_compressed(out / "probe.npz", **rows, **packets)


def experiment(out):
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            "The fixed step-1200 checkpoint differs from the recorded trial"
        )
    trial = trial_for(
        Path("evaluation/outputs/approach_terminal_v1"), "final_static_front_1"
    )
    config = yaml.safe_load((out / "settings.yaml").read_text())["approach_visitor"]
    backend = prepare_sim_config(scene=config["scene"], output_dir=out)
    setup = load_configuration(
        Path.cwd(), backend_path=backend, bootstrap_override=str(out / "bootstrap")
    )
    if setup["errors"]:
        raise RuntimeError(setup["errors"])
    with ExitStack() as stack:
        sim = create_simulator(backend, gui=False)
        stack.callback(sim.close)
        physics = G1Simulation(sim, out / "bootstrap/stand", HZ)
        tracker = stack.enter_context(
            open_sim_session(setup, out, planner_only=True, keep_cached_heading=True)
        )
        telemetry = zmq.Context.instance().socket(zmq.SUB)
        stack.callback(telemetry.close, 0)
        telemetry.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
        telemetry.connect("tcp://127.0.0.1:5557")
        tracker.wait_initialized(lambda: physics.step(hold=True))
        tracker.enter_control(lambda: physics.step(hold=True))
        physics.advance_for(3.5, hold=True)
        physics.wait_for_standing()
        tracker.enable_streaming(physics.step)
        replay_prefix(physics, tracker, telemetry, trial)
        measure(out, config, physics, tracker, telemetry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    experiment(parser.parse_args().output)
