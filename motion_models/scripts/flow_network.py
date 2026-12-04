"""MLP100-compatible whole-body flow and a command-conditioned arm decoder."""
import math

import torch
from torch import nn


class WholeBodyFlow(nn.Module):
    def __init__(self, observations, width):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(7 * observations, width), nn.LayerNorm(width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU())
        self.input = nn.Linear(12 * 32 + width + 5, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                                   nn.SiLU(), nn.Linear(width, width)) for _ in range(3))
        self.output = nn.Linear(width, 12 * 32)

    def encode_context(self, histories):
        return self.context(histories.flatten(1))

    def field(self, x, t, context):
        clock = torch.cat((t, torch.sin(math.pi*t), torch.cos(math.pi*t),
                           torch.sin(2*math.pi*t), torch.cos(2*math.pi*t)), dim=1)
        hidden = self.input(torch.cat((x.flatten(1), context, clock), dim=1))
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output(hidden).reshape_as(x)

    @torch.inference_mode()
    def sample(self, history, steps=6):
        context = self.encode_context(history)
        pose = history.new_zeros((len(history), 12, 32))
        for index in range(steps):
            t = history.new_full((len(history), 1), index / steps)
            first = self.field(pose, t, context)
            pose = pose + self.field(pose + 0.5 * first / steps, t + 0.5 / steps, context) / steps
        return pose


def whole_body_policy(state):
    network = WholeBodyFlow(state["obs_dim"], state["architecture"].get("width", 384))
    network.load_state_dict(state["weights"])
    return network.eval()


def arm_network(inputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 14))


class IntentArm(nn.Module):
    def __init__(self, neutral):
        super().__init__()
        self.register_buffer("neutral", torch.as_tensor(neutral).float())
        self.gesture = arm_network(3)
        self.transition = arm_network(7)

    def forward(self, condition):
        current = self.gesture(condition[..., [0, 2, 3]])
        previous = self.gesture(condition[..., [1, 4, 5]])
        weight = condition[..., 6:7]
        mixed = previous + (current - previous) * weight
        mixed = mixed + self.transition(condition[..., :7]) * (4.0 * weight * (1.0 - weight))
        return self.neutral + mixed * condition[..., 7:8]
