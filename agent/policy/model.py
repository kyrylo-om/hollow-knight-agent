"""
Policy network and its input. BC (bc/train.py) trains it from demonstrations; PPO fine-tunes the same network.

Input: obs_knight, obs_boss and obs_fsm from dataset/preprocess.py, concatenated. obs_critic_extra is never used:
it is for the critic only. Output layout: policy/actions.py.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from policy.actions import AXES, BUTTONS

POLICY_INPUTS = ("obs_knight", "obs_boss", "obs_fsm")


def policy_input(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Policy input from preprocessor arrays: (N, D) for a dataset, (D,) for one transform_frame result."""
    return np.concatenate([obs[key] for key in POLICY_INPUTS], axis=-1).astype(np.float32)


class Policy(nn.Module):
    def __init__(self, input_dim: int, hidden: list[int]):
        super().__init__()
        self.input_dim = input_dim
        self.hidden = list(hidden)
        layers: list[nn.Module] = []
        width = input_dim
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.body = nn.Sequential(*layers)
        self.buttons = nn.Linear(width, len(BUTTONS))
        self.axes = nn.ModuleDict({axis: nn.Linear(width, 3) for axis in AXES})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits: buttons (N, 3), and (N, 3) per axis."""
        z = self.body(x)
        return {"buttons": self.buttons(z), **{axis: head(z) for axis, head in self.axes.items()}}

    def config(self) -> dict:
        """Constructor arguments, stored in checkpoints (policy/checkpoint.py)."""
        return {"input_dim": self.input_dim, "hidden": self.hidden}
