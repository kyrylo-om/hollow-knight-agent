"""
Gymnasium environment over TrainMod's agent protocol (game/client.py).

Observations are raw frames (protocol.Frame), so that BC and RL agents turn them into features through the same
Preprocessor that built the training data. An action is a list of per-tick button masks (ActionButtons), one tick
each: a step of 4 masks runs 4 physics ticks and returns their 4 frames.

    env = HollowKnightEnv(boss_id=4)
    frames, info = env.reset()
    frames, reward, terminated, truncated, info = env.step([ActionButtons.RIGHT] * 4)

Reward per step: boss damage dealt as a fraction of the boss's starting HP, minus hit_penalty times masks lost as a
fraction of max health. For a boss with one HP bar, a won fight without damage sums to 1; bosses whose HP refills
between phases (False Knight) sum to more.
"""

from __future__ import annotations

from collections.abc import Sequence

import gymnasium as gym
from gymnasium import spaces

from game.client import DEFAULT_HOST, DEFAULT_PORT, TrainClient
from game.protocol import EpisodeHeader, EpisodeStatus, Frame

TERMINAL = (EpisodeStatus.KNIGHT_DIED, EpisodeStatus.BOSS_DEFEATED)


def step_reward(
    prev: Frame, frames: list[Frame], header: EpisodeHeader, boss_hp_max: int, hit_penalty: float = 1.0
) -> tuple[float, int, int]:
    """
    (reward, boss damage dealt, knight damage taken) over a step's frames, prev being the frame before them.
    Only HP drops count, tick by tick: boss HP can go back up (False Knight's armor refills between phases).
    """
    dealt = taken = 0
    for a, b in zip([prev, *frames], frames):
        dealt += max(max(a.header.boss_hp, 0) - max(b.header.boss_hp, 0), 0)
        taken += max(a.header.knight_hp - b.header.knight_hp, 0)
    return dealt / boss_hp_max - hit_penalty * taken / header.max_health, dealt, taken


class HollowKnightEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        boss_id: int | None,
        difficulty: int = 0,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        max_steps: int | None = None,
        hit_penalty: float = 1.0,
    ):
        """boss_id None waits for fights entered by hand. max_steps truncates long fights. hit_penalty weighs masks
        lost in the reward."""
        self.boss_id = boss_id
        self.difficulty = difficulty
        self.max_steps = max_steps
        self.hit_penalty = hit_penalty
        self.client = TrainClient(host, port)
        self.action_space = spaces.Sequence(spaces.Discrete(256))  # One ActionButtons mask per tick

        self.header: EpisodeHeader | None = None
        self._last: Frame | None = None
        self._boss_hp_max = 1
        self._steps = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[list[Frame], dict]:
        """options: boss_id and difficulty override the constructor's for this fight."""
        super().reset(seed=seed)
        options = options or {}
        boss_id = options.get("boss_id", self.boss_id)
        difficulty = options.get("difficulty", self.difficulty)

        if self.client.sock is None:
            self.client.connect()
        if boss_id is None and self.client.status == EpisodeStatus.IN_PROGRESS:
            raise RuntimeError("The current fight is still running, and a reset without boss_id can't end it")

        self.header, frame = self.client.reset(boss_id, difficulty)
        self._last = frame
        self._boss_hp_max = max(frame.header.boss_hp, 1)
        self._steps = 0
        return [frame], {"header": self.header, "episode": self.client.episode}

    def step(self, action: Sequence[int]) -> tuple[list[Frame], float, bool, bool, dict]:
        result = self.client.step(action)
        self._steps += 1

        reward, dealt, taken = 0.0, 0, 0
        if result.frames:
            reward, dealt, taken = step_reward(self._last, result.frames, self.header, self._boss_hp_max,
                                                self.hit_penalty)
            self._last = result.frames[-1]

        terminated = result.status in TERMINAL
        truncated = result.status == EpisodeStatus.ABORTED or (
            not terminated and self.max_steps is not None and self._steps >= self.max_steps
        )
        info = {
            "status": result.status,
            "boss_damage": dealt,
            "knight_damage": taken,
            "steps": self._steps,
            "held_mismatches": self.client.held_mismatches,
        }
        return result.frames, reward, terminated, truncated, info

    def close(self) -> None:
        self.client.close()
