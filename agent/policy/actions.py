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


def sample_action_held(outputs: dict[str, torch.Tensor], generator: torch.Generator) -> int:
    """Like to_action_held for one input, but draws each button and axis from the policy's probabilities."""
    held = 0
    pressed = torch.bernoulli(torch.sigmoid(outputs["buttons"][0]), generator=generator)
    for i, button in enumerate(BUTTONS):
        if pressed[i]:
            held |= int(button)
    for axis, flags in AXES.items():
        c = int(torch.multinomial(torch.softmax(outputs[axis][0], dim=-1), 1, generator=generator))
        if c:
            held |= int(flags[c - 1])
    return held


def tick_masks(held: int, k: int) -> list[int]:
    """Per-tick masks of one step: pulsed buttons only in the first PRESS_TICKS ticks."""
    released = held & ~int(PULSED)
    return [held if t < PRESS_TICKS else released for t in range(k)]
