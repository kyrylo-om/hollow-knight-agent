"""
Action layout of the policy, and how its outputs become per-tick button masks for game/env.py.

Outputs (CastFocus is not used: no focus or spells):
  - Jump, Attack, Dash: one yes/no logit each
  - horizontal: none / left / right, vertical: none / up / down (3 logits each)

A decision covers one step of K ticks. Attack and dash act on a new press, so they are pressed for the first
PRESS_TICKS ticks and released after; a policy that keeps choosing attack then swings every step instead of once.
Movement and jump are held all K ticks.
"""

from __future__ import annotations

import numpy as np
import torch

from game.protocol import ActionButtons

BUTTONS = (ActionButtons.JUMP, ActionButtons.ATTACK, ActionButtons.DASH)
AXES = {  # Classes: 0 = neither, 1 = first button, 2 = second button
    "horizontal": (ActionButtons.LEFT, ActionButtons.RIGHT),
    "vertical": (ActionButtons.UP, ActionButtons.DOWN),
}

PRESS_TICKS = 2  # Ticks attack and dash stay pressed at the start of a step
PULSED = ActionButtons.ATTACK | ActionButtons.DASH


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
