"""
Actor: plays a policy in the game. Every loop that plays fights (run.py now, PPO's data collection later) goes
through it, so they all use the same features, decision interval and button timing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from dataset.preprocess import Preprocessor
from game.protocol import EpisodeHeader, Frame
from policy.actions import probabilities, sample_action_held, tick_masks, to_action_held
from policy.checkpoint import load_policy, load_preprocessor
from policy.model import Policy, policy_input


class Actor:
    def __init__(self, policy: Policy, preprocessor: Preprocessor, sample: bool = False, seed: int = 0):
        """sample: draw buttons from the policy's probabilities instead of taking the most likely ones."""
        self.policy = policy
        self.preprocessor = preprocessor
        self.sample = sample
        self.generator = torch.Generator().manual_seed(seed)
        # The last decision, for logging: output probabilities (policy/actions.py probabilities, batch of 1)
        # and the ActionButtons mask chosen from them
        self.last_probabilities: dict[str, np.ndarray] | None = None
        self.last_held: int | None = None

    @classmethod
    def load(cls, model_dir: Path, sample: bool = False, seed: int = 0) -> Actor:
        return cls(load_policy(model_dir), load_preprocessor(model_dir), sample, seed)

    @property
    def boss_id(self) -> int:
        """The boss the policy was trained on."""
        return self.preprocessor.boss_id

    @property
    def ticks_per_step(self) -> int:
        """Ticks per decision (K), as in the training data."""
        return self.preprocessor.config.decision_interval

    def start_episode(self, header: EpisodeHeader, first_frame: Frame) -> None:
        self.preprocessor.start_episode(header, first_frame.header)

    @torch.no_grad()
    def act(self, frames: list[Frame]) -> list[int]:
        """Button masks for the next ticks_per_step ticks, given the frames since the last decision."""
        obs = self.preprocessor.transform_frame(frames[-1])
        outputs = self.policy(*(torch.from_numpy(part)[None] for part in policy_input(obs)))
        held = sample_action_held(outputs, self.generator) if self.sample else int(to_action_held(outputs)[0])
        self.last_probabilities = probabilities(outputs)
        self.last_held = held
        return tick_masks(held, self.ticks_per_step)
