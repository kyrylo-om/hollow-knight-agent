"""
Policy network and its input. BC (bc/train.py) trains it from demonstrations; PPO fine-tunes the same network.

Input: obs_knight, obs_boss and obs_fsm from dataset/preprocess.py, concatenated, plus the entity set (obs_entities,
entity_mask). obs_critic_extra is never used: it is for the critic only. Output layout: policy/actions.py.

Entities go through a DeepSets encoder: phi embeds each entity on its own, then max and mean pooling over the real
entities give a fixed-size summary that is concatenated with the flat input. Trained end to end with the rest.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from policy.actions import AXES, BUTTONS

FLAT_INPUTS = ("obs_knight", "obs_boss", "obs_fsm")
POLICY_INPUTS = (*FLAT_INPUTS, "obs_entities", "entity_mask")


def policy_input(obs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (flat, entities, mask) from preprocessor arrays: (N, D), (N, K, F), (N, K) for a dataset, the same without N
    for one transform_frame result.
    """
    flat = np.concatenate([obs[key] for key in FLAT_INPUTS], axis=-1).astype(np.float32)
    return flat, obs["obs_entities"].astype(np.float32), obs["entity_mask"].astype(bool)


def _mlp(width: int, hidden: list[int]) -> tuple[nn.Sequential, int]:
    """Linear + ReLU layers, and their output width."""
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    return nn.Sequential(*layers), width


def pool_entities(phi: nn.Module, entities: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """DeepSets summary (N, 2 * embed) of entities (N, K, F) with mask (N, K): max and mean of phi over real ones."""
    # phi ends in a ReLU, so zeroed padding never wins the max, and a step without entities pools to zeros
    h = phi(entities) * mask.unsqueeze(-1)
    count = mask.sum(dim=1, keepdim=True).clamp(min=1)
    return torch.cat([h.amax(dim=1), h.sum(dim=1) / count], dim=-1)


class Policy(nn.Module):
    def __init__(self, input_dim: int, entity_dim: int, hidden: list[int], entity_hidden: list[int]):
        super().__init__()
        self.input_dim = input_dim
        self.entity_dim = entity_dim
        self.hidden = list(hidden)
        self.entity_hidden = list(entity_hidden)
        self.phi, embed = _mlp(entity_dim, entity_hidden)
        self.body, width = _mlp(input_dim + 2 * embed, hidden)
        self.buttons = nn.Linear(width, len(BUTTONS))
        self.axes = nn.ModuleDict({axis: nn.Linear(width, 3) for axis in AXES})

    def forward(self, x: torch.Tensor, entities: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """x (N, D), entities (N, K, F), mask (N, K) bool. Logits: buttons (N, 4), and (N, 3) per axis."""
        z = self.body(torch.cat([x, pool_entities(self.phi, entities, mask)], dim=-1))
        return {"buttons": self.buttons(z), **{axis: head(z) for axis, head in self.axes.items()}}

    def config(self) -> dict:
        """Constructor arguments, stored in checkpoints (policy/checkpoint.py)."""
        return {
            "input_dim": self.input_dim,
            "entity_dim": self.entity_dim,
            "hidden": self.hidden,
            "entity_hidden": self.entity_hidden,
        }
