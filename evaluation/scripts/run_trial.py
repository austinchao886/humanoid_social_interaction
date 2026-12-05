"""Run the two-gesture checkpoint with measured MuJoCo feedback and native SONIC."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from itertools import count as count_from
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
import zmq

from execution_backend.sim.scripts.simulator import create_simulator
from execution_backend.sim.scripts.g1_simulation import G1Simulation
from evaluation.scripts.scenarios import CONFIG, load_settings
from evaluation.scripts.manual import ManualControls, StartupCancelled, write_json
from evaluation.scripts.sonic_session import native_tracker, start_stream
from motion_models.scripts.masked_inference import MaskedReferencePolicy
from robot_control.sonic.scripts.config import load_configuration
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ, send_reference

ROOT = Path(__file__).resolve().parents[2]
SIM_CONFIG = ROOT / "execution_backend/sim/config/config.yaml"


def record(rows, seconds, skill, state):
    if state.lowcmd_q_rad is None:
        raise RuntimeError("No measured DDS LowCmd")
    rows["time_s"].append(seconds)
    rows["physics_time_s"].append(state.physics_time_s)
    rows["requested_skill"].append(skill)
    rows["qpos"].append(state.qpos)
    rows["joint_pos_rad"].append(state.joints)
    pose = state.visitor
    rows["visitor_xy_yaw"].append([pose.x_m, pose.y_m, pose.yaw_rad])
    rows["lowcmd_q_rad"].append(state.lowcmd_q_rad)
    for side, wrist in state.wrists.items():
        local = (wrist - state.torso_position) @ state.torso_rotation
        rows[side + "_wrist_xyz_torso_m"].append(local)
        rows[side + "_wrist_height_above_shoulder_m"].append(wrist[2] - state.shoulders[side][2])


def run_policy(physics, policy, settings, stream, child, out, manual=None):
    schedule = settings["skills"]
    xy = settings["visitor"]["position_xy_m"]
    times, headings = np.array(settings["visitor"]["yaw_keyframes_deg"]).T
    rows = defaultdict(list)
    starts = []
    count = round(settings["duration_s"] * CONTROL_HZ)
    ticks = count_from(-175) if manual else range(-175, count)
    for tick in ticks:
        if manual and manual.stopped():
            if not rows["time_s"]:
                raise StartupCancelled()
            break
        if child.poll() is not None:
            raise RuntimeError("SONIC exited during the trial")
        if tick < 0:
            state = physics.read_state()
            reference = policy.warmup(tick + 175, state.root_pose, state.joints)
        else:
            seconds = tick / CONTROL_HZ
            if manual:
                skill, xy, yaw = manual.inputs(1 / CONTROL_HZ)
            else:
                yaw = math.radians(np.interp(seconds, times, headings))
                skill = next(s["skill"] for s in reversed(schedule) if seconds >= s["time_s"])
            physics.visitor.set_pose(x_m=xy[0], y_m=xy[1], yaw_rad=yaw)
            state = physics.read_state()
            reference = policy.step(
                skill=skill,
                joints=state.joints,
                joint_velocities=state.joint_velocities,
                root_pose=state.root_pose,
                root_velocity=state.root_velocity,
                visitor_xy=(state.visitor.x_m, state.visitor.y_m),
                torso_yaw=state.torso_yaw,
            )
        window = reference.trajectory_window(physics.names)
        if window is not None:
            send_reference(stream, **window)
            starts.append(reference.start_frame)
        physics.advance_control_tick()
        if tick >= 0:
            state = physics.read_state()
            record(rows, seconds, skill, state)
            if manual:
                rows["accepted_skill"].append(policy.active_skill)
                manual.update(tick, seconds, state, policy)
            if tick % 300 == 0:
                print(f"{seconds:.1f}s  {skill}", flush=True)

    np.savez_compressed(out / "executed_trajectory.npz", **rows, joint_names=physics.names,
                        reference_start_frames=starts)
    count = len(rows["time_s"])
    if manual:
        settings["skills"] = manual.schedule
        settings["duration_s"] = count / CONTROL_HZ
    return {"samples": count, "reference_windows_sent": len(starts), "nominal_hz": CONTROL_HZ}


def run(out, settings_path):
    settings = load_settings(settings_path)
    out = out.resolve()
    backend = yaml.safe_load(SIM_CONFIG.read_text())
    backend["scene"] = settings["scene"]
    backend_path = out / "backend.yaml"
    backend_path.write_text(yaml.safe_dump(backend))
    manual = ManualControls(out, settings) if settings.get("mode") == "manual" else None
    if manual:
        manual.check_startup()
    checkpoint = ROOT / settings["checkpoint"]
    config = load_configuration(ROOT, backend_path=backend_path,
                                bootstrap_override=str((out / "bootstrap").relative_to(ROOT)))
    if config["errors"]:
        raise ValueError(config["errors"])
    with ExitStack() as stack:
        sim = create_simulator(backend_path, gui=False)
        stack.callback(sim.close)
        physics = G1Simulation(sim, out / "bootstrap/stand", CONTROL_HZ)
        torch.manual_seed(26)
        torch.set_num_threads(1)
        policy = MaskedReferencePolicy(checkpoint, physics.names, physics.limits, settings["skills"][0]["skill"])
        endpoint = config["sonic"]["reference_stream"]
        stream = zmq.Context.instance().socket(zmq.PUB)
        stack.callback(stream.close, 0)
        stream.bind(f"tcp://{endpoint['host']}:{endpoint['port']}")
        child = stack.enter_context(native_tracker(config, out, stream))
        log = stack.enter_context((out / "sonic.log").open(errors="replace"))
        if manual:
            physics.startup_check = manual.check_startup
            write_json(out / "phase.json", {"phase": "initializing"})
        start_stream(child, log, stream, physics)
        physics.startup_check = None
        if manual:
            write_json(out / "phase.json", {"phase": "warmup"})
        summary = run_policy(physics, policy, settings, stream, child, out, manual)
        if manual:
            write_json(out / "phase.json", {"phase": "saving"})
    if "motion name: streamed" not in (out / "sonic.log").read_text(errors="replace"):
        raise RuntimeError("SONIC did not confirm streamed motion")
    summary.update(settings=settings, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (out / "trial.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    try:
        run(args.output, args.config)
    except StartupCancelled:
        write_json(args.output / "phase.json", {"phase": "cancelled"})
