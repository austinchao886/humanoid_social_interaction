"""Replay measured physics and policy history up to a specified live decision."""

import hashlib
import json

import mujoco
import numpy as np


STATE = mujoco.mjtState.mjSTATE_INTEGRATION
# LowState includes accelerations, estimated torques and secondary IMU velocity.
DERIVED = ("qacc", "actuator_force", "cvel")


def digest(*arrays):
    result = hashlib.sha256()
    for value in arrays:
        result.update(np.ascontiguousarray(value).tobytes())
    return result.hexdigest()


class PairedStart:
    def __init__(self, physics, policy, settings, workspace, output):
        cfg = settings["paired_start"]
        self.fork = cfg["fork_tick"]
        self.period = cfg["replan_ticks"]
        self.initial_yaw_study = "pelvis_yaw_study" in settings and self.fork == 0 and self.period == 20
        if (
            self.period not in (10, 20)
            or type(self.fork) is not int
            or (self.fork < 10 and not self.initial_yaw_study)
            or self.fork % 10
            or self.fork >= round(settings["duration_s"] * 50)
        ):
            raise ValueError("Expected a 10-tick boundary and a 10- or 20-tick replan period")
        if settings.get("paired_probe") or not settings.get("pilot", {}).get("yield_response"):
            raise ValueError("Paired starts require a live yielding policy")
        self.physics = physics
        self.output = output
        self.limit = (policy.warmup_ticks + self.fork) * physics.substeps
        self.size = mujoco.mj_stateSize(physics.model, STATE)
        self.row = 0
        self.key = json.dumps(
            dict(
                fork=self.fork,
                route=settings["pilot"],
                scene=settings["scene"],
                checkpoint=hashlib.sha256(
                    (workspace / settings["checkpoint"]).read_bytes()
                ).hexdigest(),
            ),
            sort_keys=True,
        )
        self.replay = cfg.get("source")
        if self.replay:
            path = (workspace / self.replay).resolve()
            path.relative_to((workspace / "evaluation/outputs").resolve())
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["key"]) != self.key:
                    raise ValueError("Paired start source does not match this trial")
                self.states = saved["integration"]
                self.derived = {k: saved[k] for k in DERIVED}
                self.source_digest = str(saved["fork_digest"])
            if self.states.shape != (self.limit + 1, self.size):
                raise ValueError("Incomplete physics prefix")
        else:
            if self.period != 10 and not self.initial_yaw_study:
                raise ValueError("Capture common history at the default inference period")
            self.states = np.empty((self.limit + 1, self.size))
            self.derived = {
                k: np.empty((self.limit + 1, *getattr(physics.data, k).shape)) for k in DERIVED
            }
        self.sync()

    def sync(self):
        data = self.physics.data
        model = self.physics.model
        if self.replay:
            mujoco.mj_setState(model, data, self.states[self.row], STATE)
            mujoco.mj_forward(model, data)
            mujoco.mj_setState(model, data, self.states[self.row], STATE)
            for k in DERIVED:
                getattr(data, k)[:] = self.derived[k][self.row]
        else:
            mujoco.mj_getState(model, data, self.states[self.row], STATE)
            for k in DERIVED:
                self.derived[k][self.row] = getattr(data, k)

    def advance(self):
        self.physics.step()
        if self.row < self.limit:
            self.row += 1
            self.sync()

    def allow_replan(self, tick):
        if self.initial_yaw_study:
            return tick % self.period == 0
        return tick < self.fork or (tick - self.fork + 10) % self.period == 0

    def verify(self, policy, state, geometry):
        if self.row != self.limit:
            raise ValueError("Branch did not reach the specified physics substep")
        raw = np.empty(self.size)
        mujoco.mj_getState(self.physics.model, self.physics.data, raw, STATE)
        fingerprint = digest(
            raw,
            state.joints,
            state.joint_velocities,
            state.root_velocity,
            [state.torso_yaw],
            geometry.origin,
            geometry.velocity,
            np.asarray(policy.history),
            policy.plan,
            policy.rates,
            [] if policy.last_pose is None else policy.last_pose,
            [] if policy.previous_visitor_xy is None else policy.previous_visitor_xy,
            [-1.0 if policy.previous_time_s is None else policy.previous_time_s, policy.frame, policy.plan_start],
        )
        if self.replay and fingerprint != self.source_digest:
            raise ValueError(
                f"Fork state and model history mismatch: {fingerprint} vs {self.source_digest}"
            )
        if not self.replay:
            np.savez_compressed(
                self.output / "prefix.npz",
                key=self.key,
                integration=self.states,
                fork_digest=fingerprint,
                **self.derived,
            )
        report = dict(
            fork_tick=self.fork,
            seconds=self.fork / 50,
            replan_ticks=self.period,
            source=self.replay,
            fork_digest=fingerprint,
            lowcmd_q_rad=state.lowcmd_q_rad,
        )
        (self.output / "fork.json").write_text(json.dumps(report, indent=2) + "\n")

    def record_plan(self, reference):
        np.savez_compressed(
            self.output / "fork_plan.npz",
            pose=reference.future_pose,
            first_frame=reference.start_frame,
            fork_tick=self.fork,
        )
