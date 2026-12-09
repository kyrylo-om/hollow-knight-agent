#!/usr/bin/env python3
"""
Plays a trained BC policy (bc/train.py output) against the game through TrainMod and reports how it does.

Every K ticks (the preprocessor's decision interval) the policy picks the buttons for the next K ticks.
Attack and dash act on a new press, so they are pressed for the first PRESS_TICKS ticks and released after;
a policy that keeps choosing attack then swings every step instead of once. Movement and jump are held all K ticks.

Usage (from agent/):
    python -m bc.run --run ../runs/false_knight1 --episodes 20
    python -m bc.run --run ../runs/false_knight1 --episodes 20 --sample    # sample buttons instead of the most likely
"""

from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch

from bc.policy import AXES, BUTTONS, load_policy, policy_input, to_action_held
from dataset.preprocess import Preprocessor
from game.client import DEFAULT_HOST, DEFAULT_PORT
from game.env import HollowKnightEnv
from game.protocol import BOSS_NAMES, FRAME_DT, ActionButtons, EpisodeStatus

PRESS_TICKS = 2  # Ticks attack and dash stay pressed at the start of a step
PULSED = ActionButtons.ATTACK | ActionButtons.DASH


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


@dataclass
class Result:
    status: EpisodeStatus
    seconds: float
    damage_taken: int
    boss_damage: int  # Summed per tick: boss HP can refill between phases (False Knight)


def play_episode(env: HollowKnightEnv, pre: Preprocessor, policy, args, generator) -> Result:
    k = pre.config.decision_interval
    frames, info = env.reset()
    header, first = info["header"], frames[0]
    pre.start_episode(header, first.header)

    last = first
    boss_damage = 0
    status = EpisodeStatus.IN_PROGRESS
    while status == EpisodeStatus.IN_PROGRESS:
        x = torch.from_numpy(policy_input(pre.transform_frame(last.header)))[None]
        with torch.no_grad():
            outputs = policy(x)
        held = sample_action_held(outputs, generator) if args.sample else int(to_action_held(outputs)[0])

        frames, _, terminated, truncated, info = env.step(tick_masks(held, k))
        boss_damage += info["boss_damage"]
        if frames:
            last = frames[-1]
        if terminated or truncated:
            status = info["status"] if info["status"] != EpisodeStatus.IN_PROGRESS else EpisodeStatus.ABORTED

    return Result(
        status=status,
        seconds=(last.header.frame_id - first.header.frame_id) * FRAME_DT,
        damage_taken=first.header.knight_hp - last.header.knight_hp,
        boss_damage=boss_damage,
    )


def print_summary(results: list[Result]) -> None:
    finished = [r for r in results if r.status != EpisodeStatus.ABORTED]
    wins = [r for r in finished if r.status == EpisodeStatus.BOSS_DEFEATED]
    print(f"\n{len(results)} fights, {len(results) - len(finished)} aborted or cut off")
    if not finished:
        return
    print(f"  win rate:     {len(wins) / len(finished):.1%} ({len(wins)}/{len(finished)})")
    print(f"  damage taken: mean {statistics.mean(r.damage_taken for r in finished):.2f} masks")
    print(f"  boss damage:  mean {statistics.mean(r.boss_damage for r in finished):.0f} HP dealt")
    print(f"  fight length: mean {statistics.mean(r.seconds for r in finished):.1f} s")
    if wins:
        print(f"  in wins:      damage {statistics.mean(r.damage_taken for r in wins):.2f} masks, "
              f"length {statistics.mean(r.seconds for r in wins):.1f} s")


def main():
    parser = argparse.ArgumentParser(description="Play a BC policy against the game and report the win rate.")
    parser.add_argument("--run", type=Path, required=True, help="bc/train.py output folder (policy.pt, preprocessor.json)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--boss", type=int, default=None, help="Boss id (default: the preprocessor's boss)")
    parser.add_argument("--difficulty", type=int, default=0, help="0 Attuned, 1 Ascended, 2 Radiant")
    parser.add_argument("--sample", action="store_true", help="Sample actions instead of taking the most likely")
    parser.add_argument("--max-seconds", type=float, default=300.0, help="Cut a fight off after this much game time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    pre = Preprocessor.load(args.run / "preprocessor.json")
    policy = load_policy(args.run / "policy.pt")
    generator = torch.Generator().manual_seed(args.seed)

    boss_id = args.boss if args.boss is not None else pre.boss_id
    max_steps = int(args.max_seconds / (FRAME_DT * pre.config.decision_interval))
    env = HollowKnightEnv(boss_id, args.difficulty, args.host, args.port, max_steps=max_steps)
    print(f"Playing {BOSS_NAMES.get(boss_id, boss_id)} with {args.run} "
          f"({'sampled' if args.sample else 'most likely'} actions)")

    results: list[Result] = []
    try:
        for i in range(1, args.episodes + 1):
            result = play_episode(env, pre, policy, args, generator)
            results.append(result)
            print(f"fight {i:3d}: {result.status.name:<14} {result.seconds:6.1f} s, "
                  f"damage taken {result.damage_taken}, boss damage {result.boss_damage}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()
        print_summary(results)
        if env.client.held_mismatches:
            print(f"  warning: the game read other buttons than sent on {env.client.held_mismatches} ticks")


if __name__ == "__main__":
    main()
