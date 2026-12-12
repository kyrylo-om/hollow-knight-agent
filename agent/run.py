#!/usr/bin/env python3
"""
Plays a trained policy against the game through TrainMod, reports how it does and records every fight. Works on
any model folder (policy/checkpoint.py), whichever stage trained it.

Each invocation writes data/runs/<model name>/<date_time>/: config.json, fights.csv (one row per fight), and per fight
fights/NNN.bin (every tick, in RecordMod's format) and fights/NNN_decisions.npz (the policy's probabilities and
choice at every decision). It only records: statistics and plots are made from these files later.

Usage:
    hk-run --model false_knight1 --episodes 20
    hk-run --model false_knight1 --episodes 20 --sample   # sampled buttons, not the most likely
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from game.client import DEFAULT_HOST, DEFAULT_PORT
from game.env import HollowKnightEnv
from game.protocol import BOSS_NAMES, FRAME_DT, EpisodeHeader, EpisodeStatus, Frame, write_episode
from paths import MODELS_DIR, RUNS_DIR, find
from policy.actions import PRESS_TICKS, output_layout
from policy.actor import Actor



@dataclass
class Result:  # One row of fights.csv
    fight: int
    outcome: str  # EpisodeStatus name: BOSS_DEFEATED, KNIGHT_DIED, or ABORTED (cut off, or the game ended it)
    seconds: float  # Game time
    steps: int  # Decisions taken
    hits_taken: int  # Ticks on which the knight's HP dropped
    hits_landed: int  # Ticks on which the boss's HP dropped
    boss_damage: int  # Summed per tick: boss HP can refill between phases (False Knight)
    held_mismatches: int  # Ticks on which the game read other buttons than the ones sent; should be 0


@dataclass
class Fight:
    result: Result
    header: EpisodeHeader
    frames: list[Frame]  # Every tick, from the reset's first frame
    decisions: dict[str, np.ndarray]  # One row per decision: fights/NNN_decisions.npz


def _drops(values: list[int]) -> int:
    return sum(b < a for a, b in zip(values, values[1:]))


def fight_result(
    fight: int, status: EpisodeStatus, frames: list[Frame], steps: int, boss_damage: int, held_mismatches: int
) -> Result:
    """A fight's row of fights.csv; frames: every tick, from the reset's first frame."""
    return Result(
        fight=fight,
        outcome=status.name,
        seconds=round((frames[-1].header.frame_id - frames[0].header.frame_id) * FRAME_DT, 3),
        steps=steps,
        hits_taken=_drops([f.header.knight_hp for f in frames]),
        hits_landed=_drops([max(f.header.boss_hp, 0) for f in frames]),
        boss_damage=boss_damage,
        held_mismatches=held_mismatches,
    )


def play_episode(env: HollowKnightEnv, actor: Actor, fight: int) -> Fight:
    frames, info = env.reset()
    header, first = info["header"], frames[0]
    actor.start_episode(header, first)
    mismatches_before = env.client.held_mismatches

    recorded = list(frames)
    frame_ids, held, probs = [], [], []
    boss_damage = 0
    status = EpisodeStatus.IN_PROGRESS
    while status == EpisodeStatus.IN_PROGRESS:
        masks = actor.act(frames)
        frame_ids.append(frames[-1].header.frame_id)
        held.append(actor.last_held)
        probs.append(actor.last_probabilities)

        frames, _, terminated, truncated, info = env.step(masks)
        recorded += frames
        boss_damage += info["boss_damage"]
        if terminated or truncated:
            status = info["status"] if info["status"] != EpisodeStatus.IN_PROGRESS else EpisodeStatus.ABORTED

    result = fight_result(fight, status, recorded, len(held), boss_damage,
                          env.client.held_mismatches - mismatches_before)
    decisions = {
        "frame_id": np.array(frame_ids, dtype=np.uint32),  # Frame the decision was made on
        "held": np.array(held, dtype=np.uint8),  # ActionButtons mask chosen
        **{key: np.concatenate([p[key] for p in probs]).astype(np.float32) for key in probs[0]},
    }
    return Fight(result, header, recorded, decisions)


def git_state() -> dict:
    def git(*command: str) -> str:
        cwd = Path(__file__).parent
        return subprocess.run(["git", *command], cwd=cwd, capture_output=True, text=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain", "-uno"))}
    except OSError:
        return {"commit": None, "dirty": None}


def print_summary(results: list[Result]) -> None:
    finished = [r for r in results if r.outcome != EpisodeStatus.ABORTED.name]
    wins = [r for r in finished if r.outcome == EpisodeStatus.BOSS_DEFEATED.name]
    print(f"\n{len(results)} fights, {len(results) - len(finished)} aborted or cut off")
    if not finished:
        return
    print(f"  win rate:     {len(wins) / len(finished):.1%} ({len(wins)}/{len(finished)})")
    print(f"  hits taken:   mean {statistics.mean(r.hits_taken for r in finished):.2f}")
    print(f"  boss damage:  mean {statistics.mean(r.boss_damage for r in finished):.0f} HP dealt")
    print(f"  fight length: mean {statistics.mean(r.seconds for r in finished):.1f} s")
    if wins:
        print(f"  in wins:      hits taken {statistics.mean(r.hits_taken for r in wins):.2f}, "
              f"length {statistics.mean(r.seconds for r in wins):.1f} s")


def main():
    parser = argparse.ArgumentParser(description="Play a trained policy against the game and report the win rate.")
    parser.add_argument("--model", type=find(MODELS_DIR), required=True,
                        help="Model folder (policy.pt, preprocessor.json), or its name in data/models/")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to run (default 20)")
    parser.add_argument("--boss", type=int, default=None, help="Boss id (default: the one the policy was trained on)")
    parser.add_argument("--difficulty", type=int, default=0, help="0 Attuned, 1 Ascended, 2 Radiant")
    parser.add_argument("--sample", action="store_true", help="Sample actions instead of taking the most likely")
    parser.add_argument("--max-seconds", type=float, default=300.0, help="Cut a fight off after this much game time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    actor = Actor.load(args.model, sample=args.sample, seed=args.seed)
    boss_id = args.boss if args.boss is not None else actor.boss_id
    max_steps = int(args.max_seconds / (FRAME_DT * actor.ticks_per_step))
    env = HollowKnightEnv(boss_id, args.difficulty, args.host, args.port, max_steps=max_steps)
    hello = env.client.connect()

    started = datetime.now()
    out = RUNS_DIR / args.model.resolve().name / started.strftime("%Y%m%d_%H%M%S")
    (out / "fights").mkdir(parents=True)
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "boss_id": boss_id,
        "boss_name": BOSS_NAMES.get(boss_id, str(boss_id)),
        "ticks_per_step": actor.ticks_per_step,
        "press_ticks": PRESS_TICKS,
        "outputs": output_layout(),  # Columns of the probability arrays in fights/NNN_decisions.npz
        "game": {"protocol_version": hello.version, "fixed_clock": hello.fixed_clock, "fixed_dt": hello.fixed_dt},
        "git": git_state(),
        "started": started.isoformat(timespec="seconds"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Playing {BOSS_NAMES.get(boss_id, boss_id)} with {args.model} "
          f"({'sampled' if args.sample else 'most likely'} actions), recording to {out}")

    results: list[Result] = []
    try:
        with open(out / "fights.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(Result.__dataclass_fields__))
            writer.writeheader()
            for i in range(1, args.episodes + 1):
                wall_start = time.monotonic()
                fight = play_episode(env, actor, i)
                wall_seconds = time.monotonic() - wall_start
                write_episode(out / "fights" / f"{i:03d}.bin", fight.header, fight.frames)
                np.savez(out / "fights" / f"{i:03d}_decisions.npz", **fight.decisions)
                writer.writerow(asdict(fight.result))
                f.flush()

                r = fight.result
                results.append(r)
                print(f"fight {i:3d}: {r.outcome:<14} actual {wall_seconds:6.1f} s, game {r.seconds:6.1f} s, "
                      f"hits taken {r.hits_taken}, hits dealt {r.hits_landed}")
    except KeyboardInterrupt:
        print("\nStopped (the fight in progress is not recorded).")
    finally:
        env.close()
        print_summary(results)
        if env.client.held_mismatches:
            print(f"  warning: the game read other buttons than sent on {env.client.held_mismatches} ticks")


if __name__ == "__main__":
    main()
