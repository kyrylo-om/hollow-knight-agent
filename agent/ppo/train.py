#!/usr/bin/env python3
"""
PPO fine-tuning of a BC policy against the game (TrainMod), with a KL penalty that keeps it near the BC policy.

Usage:
    hk-ppo-train --bc bc_fk --out ppo_fk
    hk-ppo-train --out ppo_fk --resume   # continues with the settings stored in config.json

Each iteration plays whole fights with sampled actions until it has --steps-per-iter decisions, then updates the
critic and the actor (clipped PPO plus --kl-bc times the KL to the BC policy). The first --critic-warmup iterations
train only the critic, so that advantages from an untrained critic don't move the actor.

Writes the model to --out, a model folder that hk-run plays as it is:
  policy.pt, preprocessor.json latest actor; the BC model's preprocessor.json, unchanged
  ppo_state.pt                 actor, critic, optimizers, counters and RNG states: what --resume reads
  checkpoints/<out>_itNNNN/    actor snapshot every --save-every iterations, a model folder each
and the run's record to data/runs/<out name>/train/ (hk-run's evaluations of the model go next to it):
  config.json                  settings, boss, game clock, git commit, start and resume times
  fights.csv                   one row per training fight: run.py's columns plus iteration, total_steps, wall_hours,
                               return
  updates.csv                  one row per iteration: losses and diagnostics
  fights/NNNNN.bin             every tick of every training fight, in RecordMod's format

An iteration's fights are written together with its update. A fight lost to a dropped connection is discarded.
Ctrl+C finishes the current fight, updates on the iteration's fights so far, saves and stops; a second Ctrl+C stops
at once, and --resume continues from the last saved iteration.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from game.client import DEFAULT_HOST, DEFAULT_PORT, GameError, ProtocolError
from game.env import HollowKnightEnv
from game.protocol import BOSS_NAMES, FRAME_DT, EpisodeHeader, EpisodeStatus, Frame, write_episode
from paths import MODELS_DIR, RUNS_DIR, find, inside
from policy.actions import PRESS_TICKS, entropy, kl_divergence, log_prob
from policy.actor import Actor
from policy.checkpoint import PREPROCESSOR_FILE, load_policy, load_preprocessor, save_policy
from policy.model import Policy, _mlp, policy_input, pool_entities
from run import Result, fight_result, git_state

STATE_FILE = "ppo_state.pt"
CONFIG_FILE = "config.json"
MAX_GRAD_NORM = 0.5
RESUME_KEEPS = ("out", "resume", "host", "port")  # Taken from the command line on --resume, not config.json

def run_dir(out: Path) -> Path:
    """Where a PPO run's record goes: data/runs/<model name>/train/, next to hk-run's evaluations of the model."""
    return RUNS_DIR / Path(out).resolve().name / "train"


UPDATE_COLUMNS = [
    "iteration", "total_steps", "wall_hours", "fights", "actor_frozen", "policy_loss", "value_loss", "entropy",
    "kl_bc", "approx_kl", "clip_frac", "explained_variance", "steps_per_sec", "update_seconds",
]


# =============================================================================
# Critic
# =============================================================================


class Critic(nn.Module):
    """Value function: the policy's input plus obs_critic_extra (HP fractions), with its own entity encoder."""

    def __init__(self, input_dim: int, extra_dim: int, entity_dim: int, hidden: list[int], entity_hidden: list[int]):
        super().__init__()
        self.phi, embed = _mlp(entity_dim, entity_hidden)
        self.body, width = _mlp(input_dim + extra_dim + 2 * embed, hidden)
        self.value = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor, entities: torch.Tensor, mask: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        """(N,) values."""
        z = self.body(torch.cat([x, extra, pool_entities(self.phi, entities, mask)], dim=-1))
        return self.value(z).squeeze(-1)


# =============================================================================
# Collection
# =============================================================================


@dataclass
class FightData:
    header: EpisodeHeader
    frames: list[Frame]  # Every tick, from the reset's first frame
    status: EpisodeStatus  # ABORTED when cut off: the fight then bootstraps from the critic's value of bootstrap_obs
    obs: list[dict[str, np.ndarray]]  # Preprocessor arrays, one per decision
    actions: list[torch.Tensor]  # (6,) sampled action per decision
    rewards: list[float]  # Per decision, the win bonus included
    bootstrap_obs: dict[str, np.ndarray] | None  # None when the fight ended (no value after it)
    boss_damage: int
    held_mismatches: int


def play_fight(env: HollowKnightEnv, actor: Actor, win_bonus: float) -> FightData:
    frames, info = env.reset()
    header = info["header"]
    actor.start_episode(header, frames[0])
    mismatches_before = env.client.held_mismatches

    recorded = list(frames)
    obs, actions, rewards = [], [], []
    boss_damage = 0
    while True:
        masks = actor.act(frames)
        obs.append(actor.last_obs)
        actions.append(actor.last_action[0])

        frames, reward, terminated, truncated, info = env.step(masks)
        recorded += frames
        boss_damage += info["boss_damage"]
        if terminated and info["status"] == EpisodeStatus.BOSS_DEFEATED:
            reward += win_bonus
        rewards.append(reward)
        if terminated or truncated:
            break

    if terminated:
        status, bootstrap = info["status"], None
    else:  # Cut off: the value after the last step comes from the critic
        status = EpisodeStatus.ABORTED
        bootstrap = actor.preprocessor.transform_frame(frames[-1]) if frames else obs[-1]
    return FightData(header, recorded, status, obs, actions, rewards, bootstrap, boss_damage,
                     env.client.held_mismatches - mismatches_before)


def _stack(obs: list[dict[str, np.ndarray]]) -> tuple[torch.Tensor, ...]:
    """Preprocessor arrays -> (flat, entities, mask, critic_extra) tensors: Critic.forward's arguments."""
    stacked = {key: np.stack([o[key] for o in obs]) for key in obs[0]}
    return tuple(torch.from_numpy(part) for part in (*policy_input(stacked), stacked["obs_critic_extra"]))


@dataclass
class Batch:
    inputs: tuple[torch.Tensor, ...]  # (flat, entities, mask, critic_extra)
    actions: torch.Tensor
    old_log_prob: torch.Tensor
    bc_outputs: dict[str, torch.Tensor]
    values: torch.Tensor  # Critic's values at collection
    advantages: torch.Tensor
    returns: torch.Tensor


@torch.no_grad()
def make_batch(fights: list[FightData], policy: Policy, bc: Policy, critic: Critic, gamma: float, lam: float) -> Batch:
    """Values, GAE advantages and returns per fight, and the old and BC policies' outputs, for one update."""
    inputs = _stack([o for f in fights for o in f.obs])
    actions = torch.stack([a for f in fights for a in f.actions])
    values = critic(*inputs)
    bootstraps = [f.bootstrap_obs for f in fights if f.bootstrap_obs is not None]
    bootstrap_values = iter(critic(*_stack(bootstraps)).tolist() if bootstraps else [])

    advantages = torch.zeros(len(actions))
    start = 0
    for f in fights:
        end = start + len(f.rewards)
        next_value = next(bootstrap_values) if f.bootstrap_obs is not None else 0.0
        running = 0.0
        for t in reversed(range(start, end)):
            delta = f.rewards[t - start] + gamma * next_value - values[t].item()
            running = delta + gamma * lam * running
            advantages[t] = running
            next_value = values[t].item()
        start = end

    policy_inputs = inputs[:3]
    return Batch(
        inputs=inputs,
        actions=actions,
        old_log_prob=log_prob(policy(*policy_inputs), actions),
        bc_outputs=bc(*policy_inputs),
        values=values,
        advantages=advantages,
        returns=advantages + values,
    )


# =============================================================================
# Update
# =============================================================================


def update(batch: Batch, policy: Policy, critic: Critic, opt_actor, opt_critic, args, actor_frozen: bool,
           generator: torch.Generator) -> dict:
    """PPO epochs over the batch. Returns updates.csv's loss and diagnostic columns."""
    n = len(batch.actions)
    advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
    value_losses, policy_losses, approx_kls, clip_fracs = [], [], [], []

    for _ in range(args.epochs):
        for idx in torch.randperm(n, generator=generator).split(args.minibatch):
            inputs = tuple(part[idx] for part in batch.inputs)

            value_loss = 0.5 * (critic(*inputs) - batch.returns[idx]).pow(2).mean()
            opt_critic.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), MAX_GRAD_NORM)
            opt_critic.step()
            value_losses.append(value_loss.item())
            if actor_frozen:
                continue

            outputs = policy(*inputs[:3])
            log_ratio = log_prob(outputs, batch.actions[idx]) - batch.old_log_prob[idx]
            ratio = log_ratio.exp()
            adv = advantages[idx]
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
            kl_bc = kl_divergence(outputs, {key: value[idx] for key, value in batch.bc_outputs.items()}).mean()
            opt_actor.zero_grad()
            (policy_loss + args.kl_bc * kl_bc).backward()
            nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            opt_actor.step()

            policy_losses.append(policy_loss.item())
            with torch.no_grad():
                approx_kls.append(((ratio - 1) - log_ratio).mean().item())
                clip_fracs.append(((ratio - 1).abs() > args.clip).float().mean().item())

    with torch.no_grad():  # The policy after the update, on the whole batch
        outputs = policy(*batch.inputs[:3])
        returns_var = batch.returns.var().item()
        return {
            "actor_frozen": int(actor_frozen),
            "policy_loss": _mean(policy_losses),
            "value_loss": _mean(value_losses),
            "entropy": entropy(outputs).mean().item(),
            "kl_bc": kl_divergence(outputs, batch.bc_outputs).mean().item(),
            "approx_kl": _mean(approx_kls),
            "clip_frac": _mean(clip_fracs),
            "explained_variance": 1 - (batch.returns - batch.values).var().item() / returns_var if returns_var else None,
        }


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


# =============================================================================
# Saving
# =============================================================================


def save_state(path: Path, counters: dict, policy, critic, opt_actor, opt_critic, actor, generator) -> None:
    """Everything --resume needs. Written to a temporary file first, so a crash never leaves a broken state."""
    state = {
        **counters,
        "policy": policy.state_dict(),
        "critic": critic.state_dict(),
        "opt_actor": opt_actor.state_dict(),
        "opt_critic": opt_critic.state_dict(),
        "rng": torch.get_rng_state(),
        "actor_rng": actor.generator.get_state(),
        "update_rng": generator.get_state(),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


class StopRequest:
    """First Ctrl+C: stop after the current fight. Second: the usual KeyboardInterrupt."""

    def __init__(self):
        self.requested = False
        signal.signal(signal.SIGINT, self._handle)

    def _handle(self, signum, frame):
        self.requested = True
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print("\nStopping after this fight, then updating and saving (Ctrl+C again to stop at once)")


# =============================================================================
# Main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a BC policy with PPO against the game.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--bc", type=find(MODELS_DIR), help="BC model folder to start from, or its name in data/models/")
    parser.add_argument("--out", type=inside(MODELS_DIR), required=True,
                        help="Output model folder, or a name for a folder in data/models/")
    parser.add_argument("--resume", action="store_true",
                        help="Continue the run in --out with its config.json settings (only --host and --port "
                             "are taken from the command line)")
    parser.add_argument("--steps-per-iter", type=int, default=4096,
                        help="Decisions per iteration; whole fights are played until there are this many")
    parser.add_argument("--epochs", type=int, default=4, help="PPO passes over each iteration's decisions")
    parser.add_argument("--minibatch", type=int, default=512, help="Decisions per gradient step")
    parser.add_argument("--lr-actor", type=float, default=2e-5, help="Actor learning rate")
    parser.add_argument("--lr-critic", type=float, default=3e-4, help="Critic learning rate")
    parser.add_argument("--clip", type=float, default=0.1, help="PPO ratio clip")
    parser.add_argument("--critic-warmup", type=int, default=5, help="First iterations that train only the critic")
    parser.add_argument("--kl-bc", type=float, default=0.05, help="Weight of the KL to the BC policy in the actor loss")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--win-bonus", type=float, default=1.0, help="Reward added on the last step of a won fight")
    parser.add_argument("--hit-penalty", type=float, default=1.0,
                        help="Weight of masks lost (as a fraction of max health) in the reward")
    parser.add_argument("--max-seconds", type=float, default=120.0,
                        help="Cut a fight off after this much game time; it is bootstrapped, not ended")
    parser.add_argument("--save-every", type=int, default=25, help="Iterations between actor snapshots")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for weights init, action sampling and minibatch order")
    parser.add_argument("--host", default=DEFAULT_HOST, help="TrainMod host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TrainMod port")
    args = parser.parse_args()

    config_path = run_dir(args.out) / CONFIG_FILE
    if args.resume:
        assert (args.out / STATE_FILE).exists(), f"Nothing to resume: {args.out / STATE_FILE} doesn't exist"
        stored = json.loads(config_path.read_text())["args"]
        for key, value in stored.items():
            if key not in RESUME_KEEPS:
                setattr(args, key, Path(value) if key == "bc" else value)
    else:
        assert args.bc is not None, "--bc is required (except with --resume)"
        assert not (args.out / STATE_FILE).exists(), (
            f"{args.out} already holds a PPO run: pass --resume to continue it, or choose another --out"
        )
        assert not run_dir(args.out).exists(), (
            f"{run_dir(args.out)} holds the record of an earlier run: delete it, or choose another --out"
        )
    return args


def main():
    args = parse_args()
    out: Path = args.out
    runs = run_dir(out)
    (runs / "fights").mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    bc = load_policy(args.bc)
    policy = load_policy(args.bc)
    preprocessor_json = args.bc / PREPROCESSOR_FILE
    actor = Actor(policy, load_preprocessor(args.bc), sample=True, seed=args.seed)
    critic = Critic(policy.input_dim, 2, policy.entity_dim, policy.hidden, policy.entity_hidden)
    opt_actor = torch.optim.Adam(policy.parameters(), lr=args.lr_actor, eps=1e-5)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.lr_critic, eps=1e-5)
    generator = torch.Generator().manual_seed(args.seed + 1)
    counters = {"iteration": 0, "fights": 0, "total_steps": 0, "wall_hours": 0.0}

    if args.resume:
        state = torch.load(out / STATE_FILE, weights_only=True)
        policy.load_state_dict(state["policy"])
        critic.load_state_dict(state["critic"])
        opt_actor.load_state_dict(state["opt_actor"])
        opt_critic.load_state_dict(state["opt_critic"])
        torch.set_rng_state(state["rng"])
        actor.generator.set_state(state["actor_rng"])
        generator.set_state(state["update_rng"])
        counters = {key: state[key] for key in counters}
        print(f"Resuming {out} after iteration {counters['iteration']} ({counters['fights']} fights)")

    boss_id = actor.boss_id
    max_steps = int(args.max_seconds / (FRAME_DT * actor.ticks_per_step))
    env = HollowKnightEnv(boss_id, host=args.host, port=args.port, max_steps=max_steps,
                          hit_penalty=args.hit_penalty)
    hello = env.client.connect()

    started = datetime.now()
    if args.resume:
        config = json.loads((runs / CONFIG_FILE).read_text())
        config["resumes"].append({"started": started.isoformat(timespec="seconds"),
                                  "after_iteration": counters["iteration"], "git": git_state()})
    else:
        config = {
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "boss_id": boss_id,
            "boss_name": BOSS_NAMES.get(boss_id, str(boss_id)),
            "ticks_per_step": actor.ticks_per_step,
            "press_ticks": PRESS_TICKS,
            "game": {"protocol_version": hello.version, "fixed_clock": hello.fixed_clock, "fixed_dt": hello.fixed_dt},
            "git": git_state(),
            "started": started.isoformat(timespec="seconds"),
            "resumes": [],
        }
    (runs / CONFIG_FILE).write_text(json.dumps(config, indent=2))

    mode = "a" if args.resume else "w"
    fights_file = open(runs / "fights.csv", mode, newline="")
    updates_file = open(runs / "updates.csv", mode, newline="")
    fight_columns = ["fight", "iteration", "total_steps", "wall_hours",
                     *[c for c in Result.__dataclass_fields__ if c != "fight"], "return"]
    fights_csv = csv.DictWriter(fights_file, fieldnames=fight_columns)
    updates_csv = csv.DictWriter(updates_file, fieldnames=UPDATE_COLUMNS)
    if not args.resume:
        fights_csv.writeheader()
        updates_csv.writeheader()

    print(f"PPO on {BOSS_NAMES.get(boss_id, boss_id)} from {args.bc}, writing to {out} and {runs}")
    stop = StopRequest()
    wall_start = time.monotonic()
    base_hours = counters["wall_hours"]

    def hours() -> float:
        return base_hours + (time.monotonic() - wall_start) / 3600

    try:
        while not stop.requested:
            iteration = counters["iteration"] + 1
            actor_frozen = iteration <= args.critic_warmup
            warmup = f" (critic warm-up {iteration}/{args.critic_warmup})" if actor_frozen else ""
            print(f"\n━━ iteration {iteration}{warmup} " + "━" * 40)

            # Collect whole fights
            collect_start = time.monotonic()
            fights: list[FightData] = []
            rows: list[dict] = []
            steps = 0
            while steps < args.steps_per_iter and not stop.requested:
                try:
                    fight_start = time.monotonic()
                    fight = play_fight(env, actor, args.win_bonus)
                    fight_seconds = time.monotonic() - fight_start
                except (OSError, ProtocolError, GameError) as e:
                    print(f"Fight lost ({e!r}): discarded, reconnecting")
                    env.close()
                    continue
                fights.append(fight)
                steps += len(fight.rewards)
                number = counters["fights"] + len(fights)
                result = fight_result(number, fight.status, fight.frames, len(fight.rewards), fight.boss_damage,
                                      fight.held_mismatches)
                row = {key: value for key, value in asdict(result).items() if key != "fight"}
                rows.append({"fight": number, "iteration": iteration, "total_steps": counters["total_steps"] + steps,
                             "wall_hours": round(hours(), 4), **row, "return": round(sum(fight.rewards), 4)})
                print(f"  fight {number:5d}: {result.outcome:<14} actual {fight_seconds:6.1f} s, "
                      f"game {result.seconds:6.1f} s, hits taken {result.hits_taken}, hits dealt {result.hits_landed}")
            if not fights:
                break
            collect_seconds = time.monotonic() - collect_start

            # Update
            update_start = time.monotonic()
            batch = make_batch(fights, policy, bc, critic, args.gamma, args.gae_lambda)
            stats = update(batch, policy, critic, opt_actor, opt_critic, args, actor_frozen, generator)
            update_seconds = time.monotonic() - update_start

            # Save: model folder, snapshot, logs, then the resume state
            counters = {"iteration": iteration, "fights": counters["fights"] + len(fights),
                        "total_steps": counters["total_steps"] + steps, "wall_hours": hours()}
            save_policy(out, policy, preprocessor_json)
            if iteration % args.save_every == 0:
                save_policy(out / "checkpoints" / f"{out.name}_it{iteration:04d}", policy, preprocessor_json)
            for row, fight in zip(rows, fights):
                write_episode(runs / "fights" / f"{row['fight']:05d}.bin", fight.header, fight.frames)
                fights_csv.writerow(row)
            updates_csv.writerow({
                "iteration": iteration, "total_steps": counters["total_steps"],
                "wall_hours": round(counters["wall_hours"], 4), "fights": len(fights), **stats,
                "steps_per_sec": round(steps / collect_seconds, 1), "update_seconds": round(update_seconds, 2),
            })
            fights_file.flush()
            updates_file.flush()
            save_state(out / STATE_FILE, counters, policy, critic, opt_actor, opt_critic, actor, generator)

            outcomes = [f.status for f in fights]
            ev = stats["explained_variance"]
            ev = "-" if ev is None else f"{ev:.2f}"
            print(f"  ─ {len(fights)} fights: {outcomes.count(EpisodeStatus.BOSS_DEFEATED)} won, "
                  f"{outcomes.count(EpisodeStatus.KNIGHT_DIED)} died, {outcomes.count(EpisodeStatus.ABORTED)} cut off; "
                  f"mean return {np.mean([r['return'] for r in rows]):.2f}, "
                  f"hits taken {np.mean([r['hits_taken'] for r in rows]):.1f}, "
                  f"hits dealt {np.mean([r['hits_landed'] for r in rows]):.1f}")
            if actor_frozen:
                print(f"  ─ update: critic only, explained variance {ev}, value loss {stats['value_loss']:.4f}")
            else:
                print(f"  ─ update: explained variance {ev}, kl_bc {stats['kl_bc']:.4f}, "
                      f"approx_kl {stats['approx_kl']:.4f}, clipped {stats['clip_frac']:.1%}, "
                      f"entropy {stats['entropy']:.2f}")
            print(f"  ─ {steps} steps in {collect_seconds / 60:.1f} min ({steps / collect_seconds:.0f} steps/s), "
                  f"update {update_seconds:.1f} s; total {counters['total_steps']} steps, "
                  f"{counters['wall_hours']:.2f} h")
    finally:
        env.close()
        fights_file.close()
        updates_file.close()
    print(f"Stopped after iteration {counters['iteration']} ({counters['fights']} fights): {out}, {runs}")


if __name__ == "__main__":
    main()
