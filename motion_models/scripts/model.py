"""Short-horizon MLP that predicts SONIC command angles relative to the current pose."""

import torch
from torch import nn

from motion_models.scripts.observations import input_layout



class MotionMLP(nn.Module):
    def __init__(self, input_size, hidden, horizon):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, horizon * 32),
        )

    def forward(self, inputs):
        return self.net(inputs).reshape(-1, self.horizon, 32)


def load_policy(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if state["format_version"] != 1 or state["input_layout"] != input_layout(state["joint_names"], config):
        raise ValueError("Checkpoint observation layout differs from this feature builder")
    model = MotionMLP(state["input_mean"].numel(), config["hidden_units"], config["horizon_frames"])
    model.load_state_dict(state["weights"])
    return model.eval(), state
