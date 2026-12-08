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

from execution_backend.sim.scripts.simulator import create_simulator, prepare_sim_config
from execution_backend.sim.scripts.g1_simulation import G1Simulation
from evaluation.scripts.scenarios import CONFIG, load_settings
from evaluation.scripts.manual import ManualControls, StartupCancelled
from common.scripts.json_files import write_json
from motion_models.scripts.masked_inference import MaskedReferencePolicy
from robot_control.sonic.scripts.config import load_configuration
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ
from robot_control.sonic.scripts.sim_session import open_sim_session
from common.scripts.workspace import WORKSPACE_ROOT as ROOT


def record(rows, seconds, skill, state):
    if state.lowcmd_q_rad is None:
        raise RuntimeError("No measured DDS LowCmd")
    rows["time_s"].append(seconds)
    rows["physics_time_s"].append(state.physics_time_s)
    rows["requested_skill"].append(skill)
    rows["qpos"].append(state.qpos)
    rows["torso_yaw"].append(state.torso_yaw)
    rows["joint_pos_rad"].append(state.joints)
    pose = state.visitor
    rows["visitor_xy_yaw"].append([pose.x_m, pose.y_m, pose.yaw_rad])
    rows["lowcmd_q_rad"].append(state.lowcmd_q_rad)
    for side, wrist in state.wrists.items():
        local = (wrist - state.torso_position) @ state.torso_rotation
        rows[side + "_wrist_xyz_torso_m"].append(local)
        rows[side + "_wrist_height_above_shoulder_m"].append(wrist[2] - state.shoulders[side][2])


def run_policy(physics, policy, settings, tracker, out, manual=None):
    schedule = settings["skills"]
    xy = settings["visitor"]["position_xy_m"]
    times, headings = np.array(settings["visitor"]["yaw_keyframes_deg"]).T
    rows = defaultdict(list)
    starts = []
    count = round(settings["duration_s"] * CONTROL_HZ)

    def send_and_advance(reference):
        window = reference.trajectory_window(physics.names)
        if window is not None:
            tracker.send_reference(window)
            starts.append(reference.start_frame)
        physics.advance_control_tick()

    for tick in range(policy.warmup_ticks):
        if manual and manual.stopped():
            raise StartupCancelled()
        tracker.check_running()
        state = physics.read_state()
        send_and_advance(policy.warmup(tick, state.root_pose, state.joints))

    ticks = count_from() if manual else range(count)
    for tick in ticks:
        if manual and manual.stopped():
            if not rows["time_s"]:
                raise StartupCancelled()
            break
        tracker.check_running()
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
            observation_time_s=state.physics_time_s,
        )
        send_and_advance(reference)
        state = physics.read_state()
        record(rows, seconds, skill, state)
        rows["accepted_skill"].append(policy.active_skill)
        if manual:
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
    backend_path = prepare_sim_config(scene=settings["scene"], output_dir=out)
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
        tracker = stack.enter_context(open_sim_session(config, out))
        if manual:
            physics.startup_check = manual.check_startup
            write_json(out / "phase.json", {"phase": "initializing"}, atomic=True)
        def advance_held():
            physics.step(hold=True)

        tracker.wait_initialized(advance_held)
        tracker.enter_control(advance_held)
        physics.advance_for(3.5, hold=True)
        physics.wait_for_standing()
        tracker.enable_streaming(physics.step)
        physics.startup_check = None
        if manual:
            write_json(out / "phase.json", {"phase": "warmup"}, atomic=True)
        summary = run_policy(physics, policy, settings, tracker, out, manual)
        if manual:
            write_json(out / "phase.json", {"phase": "saving"}, atomic=True)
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
        write_json(args.output / "phase.json", {"phase": "cancelled"}, atomic=True)
