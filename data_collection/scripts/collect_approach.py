"""Record a native SONIC navigation demonstration in an isolated G1 simulation."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path

import msgpack
import mujoco
import numpy as np
import yaml
import zmq

from data_collection.scripts.approach_takeover import BrakeDetector, ForwardStall, MidrangeLandings, StallDetector
from data_collection.scripts.approach_route import RouteGeometry, TurnFirst
from data_collection.scripts.yield_response import CorridorFootprint, YieldResponse
from execution_backend.sim.scripts.g1_simulation import G1Simulation
from execution_backend.sim.scripts.simulator import create_simulator, prepare_sim_config
from robot_control.sonic.scripts.config import load_configuration
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ
from robot_control.sonic.scripts.sim_session import open_sim_session


def visitor_path(t, origin, cfg):
    fraction = np.clip((t - cfg["turn_start_s"]) / (cfg["turn_end_s"] - cfg["turn_start_s"]), 0, 1)
    elapsed = np.clip(t - cfg["walk_start_s"], 0, cfg["walk_end_s"] - cfg["walk_start_s"])
    xy = origin + np.array([cfg["visitor_speed_m_s"] * elapsed, 0.0])
    return xy, math.pi * (1 - fraction)


def command(state, xy, visitor_velocity, robot_velocity, walking, cfg):
    offset = xy - state.root_pose[:2]
    distance = np.linalg.norm(offset)
    direction = offset / distance
    error = distance - cfg["desired_distance_m"]
    closing = np.dot(robot_velocity - visitor_velocity, direction)
    predicted_error = error - cfg["braking_horizon_s"] * closing
    speed = np.dot(visitor_velocity, direction) + cfg["distance_gain_s_inv"] * predicted_error
    threshold = cfg["stop_error_m"] if walking else cfg["start_error_m"]
    walking = abs(error) > threshold and (not walking or predicted_error * error > 0)
    walking = walking or np.linalg.norm(visitor_velocity) > 0.02
    bearing = math.atan2(direction[1], direction[0])
    angle = bearing - state.torso_yaw
    error_yaw = math.atan2(math.sin(angle), math.cos(angle))
    heading = bearing + np.clip(cfg["facing_feedback_gain"] * error_yaw, -0.32, 0.32)
    facing = [math.cos(heading), math.sin(heading), 0.0]
    movement = [*(np.sign(speed) * direction), 0.0]
    gait_speed = np.clip(abs(speed), cfg["minimum_walk_speed_m_s"], cfg["speed_limit_m_s"])
    return int(walking), movement, facing, float(gait_speed) if walking else 0.0


MODEL_COLLECTOR = "bash evaluation/run_files/collect_with_model.sh"


def collect(out, *, start_learner=None, observation_stream=None):
    """Record one demonstration.

    Captures that run a learner checkpoint or record its observations need the two
    model hooks. Data Collection does not load models; Evaluation supplies them:
    start_learner(takeover_settings, physics, tracker) warms up the policy and returns
    an object with send(state, *, allow_replan); observation_stream(checkpoint_path)
    returns an object with record(packet, rows) and save(path).
    """
    cfg = yaml.safe_load((out / "settings.yaml").read_text())["approach_visitor"]
    if cfg.get("takeover") and start_learner is None:
        raise RuntimeError(f"This capture runs a learner checkpoint; start it with {MODEL_COLLECTOR}")
    if "native_observation_checkpoint" in cfg and observation_stream is None:
        raise RuntimeError(f"This capture records model observations; start it with {MODEL_COLLECTOR}")
    backend = prepare_sim_config(scene=cfg["scene"], output_dir=out)
    config = load_configuration(Path.cwd(), backend_path=backend, bootstrap_override=str(out / "bootstrap"))
    if config["errors"]:
        raise ValueError(config["errors"])
    rows = defaultdict(list)
    native = defaultdict(list)
    commands = []
    stream = None
    if "native_observation_checkpoint" in cfg:
        stream = observation_stream(Path(cfg["native_observation_checkpoint"]))
    with ExitStack() as stack:
        sim = create_simulator(backend, gui=False)
        stack.callback(sim.close)
        physics = G1Simulation(sim, out / "bootstrap/stand", CONTROL_HZ)
        takeover = cfg.get("takeover")
        keep = takeover.get("keep_cached_heading", False) if takeover else False
        tracker = stack.enter_context(open_sim_session(config, out, planner_only=True, keep_cached_heading=keep))
        telemetry = zmq.Context.instance().socket(zmq.SUB)
        stack.callback(telemetry.close, 0)
        telemetry.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
        telemetry.connect("tcp://127.0.0.1:5557")
        tracker.wait_initialized(lambda: physics.step(hold=True))
        tracker.enter_control(lambda: physics.step(hold=True))
        physics.advance_for(3.5, hold=True)
        physics.wait_for_standing()
        learner = start_learner(takeover, physics, tracker) if takeover else None
        detector = None
        if takeover and takeover.get("focus") == "forward":
            detector = ForwardStall(takeover)
        elif takeover:
            phase = "sidestep" if cfg["pass_speed_m_s"] else "retreat"
            detector = BrakeDetector(takeover) if takeover.get("focus") == "brake" else StallDetector(takeover, phase)
        initial = physics.read_state()
        route = RouteGeometry(initial.root_pose[:2], initial.torso_yaw, cfg) if "route_id" in cfg else None
        origin = route.origin if route else initial.root_pose[:2] + [cfg["initial_distance_m"], 0]
        landings = None
        if takeover and "handoff_range_m" in takeover:
            landings = MidrangeLandings(physics.model, origin - initial.root_pose[:2])
        turn_first = TurnFirst(cfg, CONTROL_HZ) if route else None
        teacher_hold = False
        teacher_heading_bias = 0.0
        previous = origin
        walking = False
        robot_velocity = np.zeros(2)
        start = physics.data.time
        visitor_geom = physics.model.geom("evaluation_visitor_proxy").id

        yielding = YieldResponse(cfg["yield_response"], CONTROL_HZ) if "yield_response" in cfg else None
        footprint = CorridorFootprint(physics.model, origin, route.velocity, visitor_geom) if yielding else None

        def drain():
            while telemetry.poll(0):
                packet = msgpack.unpackb(telemetry.recv()[len(b"g1_debug"):], raw=False)
                if stream is not None:
                    stream.record(packet, rows)
                for key in ("index", "body_q_measured", "body_q_target", "base_quat_target"):
                    native[key].append(packet[key])

        drain()
        native.clear()
        for tick in range(round(cfg["duration_s"] * CONTROL_HZ)):
            t = tick / CONTROL_HZ
            xy, yaw = route.pose(t) if route else visitor_path(t, origin, cfg)
            physics.visitor.set_pose(x_m=xy[0], y_m=xy[1], yaw_rad=yaw)
            state = physics.read_state()
            velocity = (xy - previous) * CONTROL_HZ
            alpha = 1 - math.exp(-1 / (CONTROL_HZ * cfg["velocity_filter_s"]))
            robot_velocity += alpha * (state.root_velocity[:2] - robot_velocity)
            mode, move, face, speed = command(state, xy, velocity, robot_velocity, walking, cfg)
            if route:
                mode, move, face, speed = turn_first.command(
                    state, xy, velocity, robot_velocity, (mode, move, face, speed)
                )
                rows["aligning"].append(not turn_first.released)
            if cfg.get("range_settle") and not takeover:
                gap = float(np.linalg.norm(xy - state.root_pose[:2]))
                still_visitor = np.linalg.norm(velocity) < 0.01
                threshold = cfg.get("range_hold_release_m", 0.092) if teacher_hold else cfg.get("range_hold_entry_m", 0.055)
                teacher_hold = still_visitor and abs(gap - cfg["desired_distance_m"]) < threshold
                if still_visitor and cfg.get("range_brake_s") and 0.92 < gap < 1.04:
                    toward_visitor = np.dot(robot_velocity, (xy-state.root_pose[:2])/gap)
                    if toward_visitor > 0.03 and gap - cfg["range_brake_s"] * toward_visitor < 0.95:
                        teacher_hold = True
                if teacher_hold:
                    mode, move, speed = 0, [0.0, 0.0, 0.0], 0.0
            if landings and detector.trigger and cfg.get("teacher_yaw_tolerance_deg") is not None:
                delta = xy - state.root_pose[:2]
                bearing = math.atan2(delta[1], delta[0])
                error = math.atan2(math.sin(bearing-state.torso_yaw), math.cos(bearing-state.torso_yaw))
                heading_error = abs(math.degrees(error))
                distance_error = abs(np.linalg.norm(delta) - cfg["desired_distance_m"])
                teacher_heading_bias = np.clip(teacher_heading_bias + cfg.get("teacher_heading_i_s", 0.0) * error / CONTROL_HZ,
                                               -cfg["turn_lead_rad"], cfg["turn_lead_rad"])
                if teacher_hold:
                    teacher_hold = distance_error <= cfg["teacher_hold_release_m"] and heading_error <= cfg["teacher_hold_release_deg"]
                else:
                    teacher_hold = distance_error <= cfg.get("teacher_hold_start_m", -1.0) and heading_error <= cfg["teacher_yaw_tolerance_deg"]
                if teacher_hold:
                    mode, move, speed = 0, [0.0, 0.0, 0.0], 0.0
                elif mode == 0 and heading_error > cfg["teacher_yaw_tolerance_deg"]:
                    mode, move, speed = 1, [0.0, 0.0, 0.0], 0.0
                heading = bearing + np.clip(cfg["facing_feedback_gain"] * error + teacher_heading_bias, -cfg["turn_lead_rad"], cfg["turn_lead_rad"])
                face = [math.cos(heading), math.sin(heading), 0.0]
            if yielding:
                if turn_first.released:
                    mode, move, face, speed = yielding.command(
                        state.root_pose[:2], xy, velocity, robot_velocity, state.torso_yaw,
                        (mode, move, face, speed),
                    )
                rows["response_phase"].append(yielding.phase)
            if isinstance(detector, ForwardStall):
                gap = np.linalg.norm(xy-state.root_pose[:2])
                eligible = landings is None or landings.ready(gap, takeover["handoff_range_m"], takeover.get("minimum_sequence", 2))
                if takeover.get("range_only_handoff"):
                    low, high = takeover["handoff_range_m"]
                    eligible = low <= gap <= high
                detector.update(t, state.root_pose[:2], xy, eligible=eligible)
                if landings and detector.trigger and "learner_landings" not in detector.trigger:
                    detector.trigger["learner_landings"] = list(landings.landings)
                    detector.trigger["learner_streak"] = landings.streak
            elif isinstance(detector, BrakeDetector):
                course = route.velocity / np.linalg.norm(route.velocity)
                if t >= cfg["walk_start_s"]:
                    detector.update(t, initial.root_pose[:2], state.root_pose[:2], xy, course, robot_velocity)
            elif detector:
                axis = yielding.normal if yielding.phase == "sidestep" else -np.asarray(face[:2])
                detector.update(t, state.root_pose[:2], yielding.phase, axis)
            if detector and detector.trigger is None:
                learner.send(state, allow_replan=tick % takeover.get("replan_ticks", 10) == 0)
            else:
                if detector and t - detector.trigger["request_s"] < .16:
                    tracker.request_planner()
                tracker.send_planner_command(mode, move, face, speed)
            walking = bool(mode)
            previous = xy
            commands.append([t, mode, *move[:2], *face[:2], speed])
            if tick % CONTROL_HZ == 0:
                print(f"{t:5.1f}s  distance={np.linalg.norm(xy-state.root_pose[:2]):.3f} m  mode={mode} v={speed:.2f}", flush=True)
            for _ in range(physics.substeps):
                data = physics.data
                mujoco.mj_kinematics(physics.model, data)
                if landings and detector.trigger is None:
                    landings.observe(data.time-start, data.qpos)
                if footprint:
                    rows["corridor_margin_m"].append(footprint.margin(data))
                rows["time_s"].append(data.time - start)
                rows["qpos"].append(data.qpos.copy())
                rows["joints"].append(data.qpos[physics.positions].copy())
                rows["joint_velocities"].append(data.qvel[physics.velocities].copy())
                rows["root_velocity"].append(data.qvel[:6].copy())
                rows["torso_yaw"].append(math.atan2(physics.torso.xmat[3], physics.torso.xmat[0]))
                pose = physics.visitor.read_pose()
                rows["visitor_xy_yaw"].append([pose.x_m, pose.y_m, pose.yaw_rad])
                rows["visitor_velocity"].append(velocity)
                rows["contact"].append(any(visitor_geom in (c.geom1, c.geom2) for c in data.contact))
                physics.step()
            drain()
            tracker.check_running()
            if detector and detector.trigger and "label_until_s" not in takeover and t - detector.trigger["request_s"] >= takeover["label_duration_s"] + .8:
                break
        if detector:
            if not detector.trigger:
                raise RuntimeError("Learner never met the stall condition")
            (out / "intervention.json").write_text(json.dumps(detector.trigger, indent=2))
        np.savez_compressed(out / "physics.npz", **rows, names=physics.names, commands=commands)
        np.savez_compressed(out / "planner.npz", **native)
        if stream is not None:
            stream.save(out / "native_pairs.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    collect(parser.parse_args().out)
