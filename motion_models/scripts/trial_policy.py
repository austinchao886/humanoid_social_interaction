"""Bridge the two experimental policies to the existing native simulation recorder."""
from collections import deque
import time

import numpy as np

from motion_generation_model.data.observations import FPS, pelvis_angles
from motion_generation_model.inference.architecture import ArchitecturePolicy
from motion_pipeline.evaluation.interactive.policies.two_intents import TwoIntentsAdapter
from motion_models.scripts.inference import predict_reference
from motion_models.scripts.masked_flow import LABELS, conditioning_at, masked_frames
from motion_models.scripts.model import load_policy


class MaskedPolicy(ArchitecturePolicy):
    def intent_condition(self, times, schedule):
        return conditioning_at(times, schedule)

    def observe(self, joints, speed, root, root_rate, target, heading=None):
        self.frame += 1
        seconds = self.frame / FPS
        active = self.intent_timeline[-1]["intent"]
        skill = next(key for key, label in LABELS.items() if active == label)
        mask = self.state["masked_policy"]["masks"][skill]
        frame = masked_frames(joints, speed, root, root_rate, np.asarray(target), seconds,
                              self.intent_condition(seconds, self.intent_timeline), self.stats["mean_x"], mask)
        self.observations.append(frame)
        return np.zeros(2)


class MainPolicy(ArchitecturePolicy):
    """Use the committed MLP's ten predictions; extend only the transport lookahead with a hold."""
    def __init__(self, path, names, limits):
        super().__init__("/motion_eval_assets/checkpoint.pt", names, limits)
        self.small = load_policy(path)
        self.names = list(names)
        self.window = deque(maxlen=32)
        self.intent_arm = None
        self.state = dict(self.state, architecture={"backbone": "main_mlp", "arm_branch": "none"})

    def observe(self, joints, speed, root, root_rate, target, heading):
        self.frame += 1
        self.window.append((joints.copy(), speed.copy(), root.copy(), np.array(target)))
        return np.zeros(2)

    def predict(self, frame, joints, root, target, target_speed):
        started = time.monotonic()
        positions, velocities, roots, visitors = (np.stack(items) for items in zip(*self.window))
        observations = {"joint_names": self.names, "measured_joint_pos_rad": positions,
                        "measured_joint_vel_rad_s": velocities, "measured_root_position_m": roots[:, :3],
                        "measured_root_quat_wxyz": roots[:, 3:], "visitor_position_xy_m": visitors[:, None, :]}
        skill = next(k for k, v in LABELS.items() if v == self.intent_timeline[-1]["intent"])
        future = predict_reference(self.small, observations, len(positions) - 1, skill)
        pose = np.r_[joints, pelvis_angles(root[3:7])]
        plan = np.vstack((pose, future, np.repeat(future[-1:], 60 - len(future), axis=0)))
        self.raw_plan = plan.copy()
        self.raw_plan_frame = frame
        self.raw_knots.append(future.copy())
        cursor = self.warmup_frames + frame
        begin = max(cursor - 4, 0)
        if self.ref is not None:
            prefix = self.ref[begin - self.ref_start:cursor - self.ref_start]
            plan = np.vstack((prefix, plan))
        else:
            begin = cursor
        self.ref = plan
        self.ref_start = begin
        self.ref_rate = np.gradient(plan[:, :29], axis=0) * FPS
        self.plan_events.append((frame, round(1e6 * (time.monotonic() - started))))


class BenchmarkPolicy(TwoIntentsAdapter):
    def __init__(self, config, names, limits, order):
        path = config["_resolved"]["checkpoint_container"]
        self.joint_names = list(names)
        self.order = np.asarray(order)
        if config["policy"]["model"] == "main":
            self.model = MainPolicy(path, names, limits)
            self.heading_step = None
        else:
            self.model = MaskedPolicy(path, names, limits)
            self.heading_step = np.deg2rad(self.model.state["masked_policy"]["heading_rate_deg_s"]) / FPS
        self.supported_intents = self.model.supported_intents
        self.required_observations = ("skill_id", "robot_state", "visitor_bearing")
        self.capabilities = {"supported_intents": self.supported_intents,
                             "required_observations": self.required_observations}
        self.reset()
