"""
Action layout of the policy, and how its outputs become per-tick button masks for game/env.py.

Outputs (no focus: the cast button is quick cast):
  - Jump, Attack, Dash, QuickCast: one yes/no logit each
  - horizontal: none / left / right, vertical: none / up / down (3 logits each)

A decision covers one step of K ticks. Attack, dash and quick cast act on a new press, so they are pressed for the first
PRESS_TICKS ticks and released after; a policy that keeps choosing attack then swings every step instead of once.
Movement and jump are held all K ticks.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from game.protocol import ActionButtons

BUTTONS = (ActionButtons.JUMP, ActionButtons.ATTACK, ActionButtons.DASH, ActionButtons.QUICK_CAST)
AXES = {  # Classes: 0 = neither, 1 = first button, 2 = second button
    "horizontal": (ActionButtons.LEFT, ActionButtons.RIGHT),
    "vertical": (ActionButtons.UP, ActionButtons.DOWN),
}

PRESS_TICKS = 2  # Ticks pulsed buttons stay pressed at the start of a step
PULSED = ActionButtons.ATTACK | ActionButtons.DASH | ActionButtons.QUICK_CAST


def output_layout() -> dict[str, list[str]]:
    """Names of the output columns: the buttons, and the classes of each axis."""
    return {
        "buttons": [b.name for b in BUTTONS],
        **{axis: ["NONE", first.name, second.name] for axis, (first, second) in AXES.items()},
    }


def probabilities(outputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """Policy outputs -> buttons (N, 4) probability each is pressed, and (N, 3) class probabilities per axis."""
    return {
        "buttons": torch.sigmoid(outputs["buttons"]).cpu().numpy(),
        **{axis: torch.softmax(outputs[axis], dim=-1).cpu().numpy() for axis in AXES},
    }


def to_action_held(outputs: dict[str, torch.Tensor]) -> np.ndarray:
    """Policy outputs -> (N,) uint8 ActionButtons bitmasks of the most likely action."""
    held = np.zeros(len(outputs["buttons"]), dtype=np.uint8)
    pressed = (outputs["buttons"] > 0).cpu().numpy()  # logit > 0 <=> probability > 0.5
    for i, button in enumerate(BUTTONS):
        held[pressed[:, i]] |= int(button)
    for axis, flags in AXES.items():
        classes = outputs[axis].argmax(dim=-1).cpu().numpy()
        for c, button in enumerate(flags, start=1):
            held[classes == c] |= int(button)
    return held


# Sampled actions are (N, len(BUTTONS) + len(AXES)) int64: one 0/1 column per button, then one class per axis.
# The policy's distribution is a product of independent parts, so log-probabilities, entropies and KLs are sums.


def sample_actions(outputs: dict[str, torch.Tensor], generator: torch.Generator) -> torch.Tensor:
    """Draws each button and axis from the policy's probabilities."""
    pressed = torch.bernoulli(torch.sigmoid(outputs["buttons"]), generator=generator).long()
    classes = [torch.multinomial(torch.softmax(outputs[axis], dim=-1), 1, generator=generator) for axis in AXES]
    return torch.cat([pressed, *classes], dim=-1)


def actions_to_held(actions: torch.Tensor) -> np.ndarray:
    """Sampled actions -> (N,) uint8 ActionButtons bitmasks."""
    actions = actions.cpu().numpy()
    held = np.zeros(len(actions), dtype=np.uint8)
    for i, button in enumerate(BUTTONS):
        held[actions[:, i] == 1] |= int(button)
    for j, flags in enumerate(AXES.values(), start=len(BUTTONS)):
        for c, button in enumerate(flags, start=1):
            held[actions[:, j] == c] |= int(button)
    return held


def log_prob(outputs: dict[str, torch.Tensor], actions: torch.Tensor) -> torch.Tensor:
    """(N,) log-probability of sampled actions under the policy outputs."""
    n = len(BUTTONS)
    logits = outputs["buttons"]
    total = -F.binary_cross_entropy_with_logits(logits, actions[:, :n].to(logits.dtype), reduction="none").sum(-1)
    for j, axis in enumerate(AXES, start=n):
        total = total + F.log_softmax(outputs[axis], dim=-1).gather(-1, actions[:, j : j + 1]).squeeze(-1)
    return total


def entropy(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """(N,) entropy of the policy's distribution."""
    logits = outputs["buttons"]
    total = F.binary_cross_entropy_with_logits(logits, torch.sigmoid(logits), reduction="none").sum(-1)
    for axis in AXES:
        logp = F.log_softmax(outputs[axis], dim=-1)
        total = total - (logp.exp() * logp).sum(-1)
    return total


def kl_divergence(p: dict[str, torch.Tensor], q: dict[str, torch.Tensor]) -> torch.Tensor:
    """(N,) KL(p || q) between two policies' distributions, given their outputs."""
    a, b = p["buttons"], q["buttons"]
    pa = torch.sigmoid(a)
    total = (pa * (F.logsigmoid(a) - F.logsigmoid(b)) + (1 - pa) * (F.logsigmoid(-a) - F.logsigmoid(-b))).sum(-1)
    for axis in AXES:
        logp, logq = F.log_softmax(p[axis], dim=-1), F.log_softmax(q[axis], dim=-1)
        total = total + (logp.exp() * (logp - logq)).sum(-1)
    return total


def tick_masks(held: int, k: int) -> list[int]:
    """Per-tick masks of one step: pulsed buttons only in the first PRESS_TICKS ticks."""
    released = held & ~int(PULSED)
    return [held if t < PRESS_TICKS else released for t in range(k)]
