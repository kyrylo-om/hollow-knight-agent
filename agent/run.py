#!/usr/bin/env python3
"""
Plays a trained policy against the game through TrainMod and reports how it does. Works on any run folder
(policy/checkpoint.py), whichever stage trained it.

Usage (from agent/):
    python -m run --run ../runs/false_knight1 --episodes 20
    python -m run --run ../runs/false_knight1 --episodes 20 --sample    # sample buttons instead of the most likely
"""

from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

from game.client import DEFAULT_HOST, DEFAULT_PORT
from game.env import HollowKnightEnv
from game.protocol import BOSS_NAMES, FRAME_DT, EpisodeStatus
from policy.actor import Actor


@dataclass
class Result:
    status: EpisodeStatus
    seconds: float
    damage_taken: int
    boss_damage: int  # Summed per tick: boss HP can refill between phases (False Knight)


def play_episode(env: HollowKnightEnv, actor: Actor) -> Result:
    frames, info = env.reset()
    first = frames[0]
    actor.start_episode(info["header"], first)

    last = first
    boss_damage = 0
    status = EpisodeStatus.IN_PROGRESS
    while status == EpisodeStatus.IN_PROGRESS:
        frames, _, terminated, truncated, info = env.step(actor.act(frames))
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
    parser = argparse.ArgumentParser(description="Play a trained policy against the game and report the win rate.")
    parser.add_argument("--run", type=Path, required=True, help="Run folder (policy.pt, preprocessor.json)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--boss", type=int, default=None, help="Boss id (default: the one the policy was trained on)")
    parser.add_argument("--difficulty", type=int, default=0, help="0 Attuned, 1 Ascended, 2 Radiant")
    parser.add_argument("--sample", action="store_true", help="Sample actions instead of taking the most likely")
    parser.add_argument("--max-seconds", type=float, default=300.0, help="Cut a fight off after this much game time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    actor = Actor.load(args.run, sample=args.sample, seed=args.seed)
    boss_id = args.boss if args.boss is not None else actor.boss_id
    max_steps = int(args.max_seconds / (FRAME_DT * actor.ticks_per_step))
    env = HollowKnightEnv(boss_id, args.difficulty, args.host, args.port, max_steps=max_steps)
    print(f"Playing {BOSS_NAMES.get(boss_id, boss_id)} with {args.run} "
          f"({'sampled' if args.sample else 'most likely'} actions)")

    results: list[Result] = []
    try:
        for i in range(1, args.episodes + 1):
            result = play_episode(env, actor)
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
