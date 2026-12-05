"""Run the two-gesture checkpoint with measured MuJoCo feedback and native SONIC."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from itertools import count as count_from
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import yaml
import zmq
from gear_sonic.envs.env_utils.joint_utils import G1_ISAACLab_ORDER

from execution_backend.sim.scripts.simulator import create_simulator
from execution_backend.sim.scripts.visitor import SimVisitor
from evaluation.scripts.scenarios import CONFIG, load_settings
from evaluation.scripts.manual import ManualControls, StartupCancelled, write_json
from evaluation.scripts.sonic_session import native_tracker, start_stream
from motion_models.scripts.masked_inference import MaskedReferencePolicy
from robot_control.sonic.scripts.config import load_configuration
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ, send_reference

ROOT = Path(__file__).resolve().parents[2]
SIM_CONFIG = ROOT / "execution_backend/sim/config/config.yaml"


class TrialPhysics:
    def __init__(self, simulator, clip):
        self.env = simulator.sim_env
        self.model = self.env.mj_model
        self.data = self.env.mj_data
        self.startup_check = None
        self.dt = simulator.sim_dt
        self.substeps = round(1 / (CONTROL_HZ * self.dt))
        if not math.isclose(self.dt * self.substeps, 1 / CONTROL_HZ):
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

    def observe(self, skill):
        actor = self.visitor.read_pose()
        return dict(skill=skill, joints=self.data.qpos[self.positions],
                    joint_velocities=self.data.qvel[self.velocities], root_pose=self.data.qpos[:7],
                    root_velocity=self.data.qvel[:6], visitor_xy=(actor.x_m, actor.y_m),
                    torso_yaw=math.atan2(self.torso.xmat[3], self.torso.xmat[0]))

    def record(self, rows, seconds, skill):
        # Forward kinematics at the integrated qpos, read on the physics thread.
        mujoco.mj_kinematics(self.model, self.data)
        pose = self.visitor.read_pose()
        rows["time_s"].append(seconds)
        rows["physics_time_s"].append(float(self.data.time))
        rows["requested_skill"].append(skill)
        rows["qpos"].append(self.data.qpos.copy())
        rows["joint_pos_rad"].append(self.data.qpos[self.positions])
        rows["visitor_xy_yaw"].append([pose.x_m, pose.y_m, pose.yaw_rad])
        low_cmd = self.env.unitree_bridge.low_cmd
        if low_cmd is None:
            raise RuntimeError("No measured DDS LowCmd")
        rows["lowcmd_q_rad"].append([motor.q for motor in low_cmd.motor_cmd[:29]])
        for side in ("left", "right"):
            wrist = self.data.body(side + "_wrist_yaw_link").xpos
            shoulder = self.data.body(side + "_shoulder_pitch_link").xpos
            local = (wrist - self.torso.xpos) @ self.torso.xmat.reshape(3, 3)
            rows[side + "_wrist_xyz_torso_m"].append(local)
            rows[side + "_wrist_height_above_shoulder_m"].append(wrist[2] - shoulder[2])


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
            reference = policy.warmup(tick + 175, physics.data.qpos[:7], physics.data.qpos[physics.positions])
        else:
            seconds = tick / CONTROL_HZ
            if manual:
                skill, xy, yaw = manual.inputs(1 / CONTROL_HZ)
            else:
                yaw = math.radians(np.interp(seconds, times, headings))
                skill = next(s["skill"] for s in reversed(schedule) if seconds >= s["time_s"])
            physics.visitor.set_pose(x_m=xy[0], y_m=xy[1], yaw_rad=yaw)
            reference = policy.step(**physics.observe(skill))
        window = reference.trajectory_window(physics.names)
        if window is not None:
            send_reference(stream, **window)
            starts.append(reference.start_frame)
        for _ in range(physics.substeps):
            physics.step()
        if tick >= 0:
            physics.record(rows, seconds, skill)
            if manual:
                rows["accepted_skill"].append(policy.active_skill)
                manual.update(tick, seconds, physics, policy)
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
        physics = TrialPhysics(sim, out / "bootstrap/stand")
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
