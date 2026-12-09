"""
BC policy: model, its input and output layout, and loading a trained one (bc/train.py output).

Policy input: obs_knight, obs_boss and obs_fsm, concatenated. obs_critic_extra is never used.
Policy output (CastFocus is not used: no focus or spells):
  - Jump, Attack, Dash: one yes/no each
  - horizontal: none / left / right, vertical: none / up / down
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from game.protocol import ActionButtons

POLICY_INPUTS = ("obs_knight", "obs_boss", "obs_fsm")
BUTTONS = (ActionButtons.JUMP, ActionButtons.ATTACK, ActionButtons.DASH)
AXES = {  # Classes: 0 = neither, 1 = first button, 2 = second button
    "horizontal": (ActionButtons.LEFT, ActionButtons.RIGHT),
    "vertical": (ActionButtons.UP, ActionButtons.DOWN),
}


def policy_input(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Policy input from preprocessor arrays: (N, D) for a dataset, (D,) for one transform_frame result."""
    return np.concatenate([obs[key] for key in POLICY_INPUTS], axis=-1).astype(np.float32)


def to_action_held(outputs: dict[str, torch.Tensor]) -> np.ndarray:
    """Policy outputs -> (N,) uint8 ActionButtons bitmasks of the most likely action (ActionPacket.action_held)."""
    held = np.zeros(len(outputs["buttons"]), dtype=np.uint8)
    pressed = (outputs["buttons"] > 0).cpu().numpy()  # logit > 0 <=> probability > 0.5
    for i, button in enumerate(BUTTONS):
        held[pressed[:, i]] |= int(button)
    for axis, flags in AXES.items():
        classes = outputs[axis].argmax(dim=-1).cpu().numpy()
        for c, button in enumerate(flags, start=1):
            held[classes == c] |= int(button)
    return held


class BCPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden: list[int]):
        super().__init__()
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


def load_policy(path) -> BCPolicy:
    """Rebuilds a trained policy from policy.pt, in eval mode on the CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = BCPolicy(checkpoint["input_dim"], checkpoint["hidden"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
