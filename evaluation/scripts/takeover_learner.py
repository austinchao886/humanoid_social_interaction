"""Run a Motion Models approach policy as the learner in a Data Collection takeover capture."""

import hashlib
from pathlib import Path

import torch

from motion_models.scripts.masked_inference import MaskedReferencePolicy


class TakeoverLearner:
    """Streams the learner's references until Data Collection hands control to the native teacher."""

    def __init__(self, policy, physics, tracker):
        self.policy = policy
        self.physics = physics
        self.tracker = tracker

    @classmethod
    def start(cls, settings, physics, tracker):
        """Load the checked checkpoint, warm the policy up and return the running learner."""
        checkpoint = Path(settings["checkpoint"])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != settings["checkpoint_sha256"]:
            raise ValueError("Learner checkpoint changed after resolving capture settings")
        torch.manual_seed(26)
        torch.set_num_threads(1)
        policy = MaskedReferencePolicy(checkpoint, physics.names, physics.limits, "approach_visitor")
        policy.direct_model_yaw = settings.get("direct_model_yaw", False)
        tracker.enable_streaming(physics.step)
        for tick in range(policy.warmup_ticks):
            state = physics.read_state()
            reference = policy.warmup(tick, state.root_pose, state.joints)
            window = reference.trajectory_window(physics.names)
            if window is not None:
                tracker.send_reference(window)
            physics.advance_control_tick()
        return cls(policy, physics, tracker)

    def send(self, state, *, allow_replan=True):
        """Send the learner's next reference window for the measured state."""
        reference = self.policy.step(
            skill="approach_visitor",
            joints=state.joints,
            joint_velocities=state.joint_velocities,
            root_pose=state.root_pose,
            root_velocity=state.root_velocity,
            visitor_xy=(state.visitor.x_m, state.visitor.y_m),
            torso_yaw=state.torso_yaw,
            observation_time_s=state.physics_time_s,
            allow_replan=allow_replan,
        )
        window = reference.trajectory_window(self.physics.names)
        if window is not None:
            self.tracker.send_reference(window)
