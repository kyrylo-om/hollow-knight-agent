#!/usr/bin/env python3
"""
Probe for TrainMod's clock and input injection. Run it during a boss fight, like test_agent.py.

The knight stands still except for a pattern that repeats every 2 seconds (100 ticks):
  tick 0:  attack (pressed for --press-ticks)
  tick 25: dash   (pressed for --press-ticks)
  tick 50: jump   (held for --jump-ticks)

Every --report seconds it prints the game speed and how long the game took to answer each action.
When the fight ends, or on Ctrl+C, it prints whether the injected buttons reached the game:
  - held echo: action_held in frame t+1 against the action sent after frame t
  - presses:   whether the game's Update saw each new press (action_pressed)
  - trials:    whether the knight actually attacked, dashed or jumped, and how high it jumped

Reference values from the human recordings: attack and dash show up in the same frame as the press,
so expect a latency of 1 tick here (the action is sent after frame t). A jump held 18+ ticks rises ~5.6.

Usage (from agent/):
    python -m tools.clock_probe
    python -m tools.clock_probe --delay-ms 30     # simulate an agent that takes 30 ms per tick
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass, field

from game.client import TrainClient
from game.protocol import FRAME_DT, ActionButtons, EpisodeStatus, FrameDataHeader, FrameFlags, KnightFlags

CYCLE = 100  # Ticks per pattern repeat (2 s)
TRIALS = {  # name: (start tick in the cycle, button, flag the knight needs to be able to do it)
    "attack": (0, ActionButtons.ATTACK, KnightFlags.CAN_ATTACK),
    "dash": (25, ActionButtons.DASH, KnightFlags.CAN_DASH),
    "jump": (50, ActionButtons.JUMP, KnightFlags.ON_GROUND),
}
BUTTONS = [button for _, button, _ in TRIALS.values()]
PRESS_WINDOW = 3  # Frames after a new press in which action_pressed must show it
WAIT_EDGES_MS = (0.5, 2.0, 8.0, 20.0)


def scheduled_action(tick: int, press_ticks: int, jump_ticks: int) -> ActionButtons:
    phase = tick % CYCLE
    action = ActionButtons.NONE
    for name, (start, button, _) in TRIALS.items():
        length = jump_ticks if name == "jump" else press_ticks
        if start <= phase < start + length:
            action |= button
    return action


def worked(name: str, f: FrameDataHeader) -> bool:
    if name == "attack":
        return bool(f.knight_flags & KnightFlags.IS_ATTACKING)
    if name == "dash":
        return bool(f.knight_flags & KnightFlags.IS_DASHING)
    return not f.knight_flags & KnightFlags.ON_GROUND and f.knight_vy > 0


@dataclass
class Trial:
    name: str
    start_tick: int
    start_y: float
    eligible: bool  # The knight could do it when the button was sent
    effect_tick: int | None = None
    max_rise: float = 0.0
    hit: bool = False  # The knight was hit during the trial

    def update(self, tick: int, f: FrameDataHeader) -> None:
        self.hit |= bool(f.flags & FrameFlags.KNIGHT_HIT)
        self.max_rise = max(self.max_rise, f.knight_y - self.start_y)
        if self.effect_tick is None and worked(self.name, f):
            self.effect_tick = tick


@dataclass
class Stats:
    ticks: int = 0
    frame_gaps: int = 0
    waits_ms: list[float] = field(default_factory=list)
    sent: dict = field(default_factory=lambda: {b: 0 for b in BUTTONS})
    echoed: dict = field(default_factory=lambda: {b: 0 for b in BUTTONS})
    spurious: dict = field(default_factory=lambda: {b: 0 for b in BUTTONS})
    presses: dict = field(default_factory=lambda: {b: 0 for b in BUTTONS})
    presses_seen: dict = field(default_factory=lambda: {b: 0 for b in BUTTONS})
    trials: list[Trial] = field(default_factory=list)


def wait_histogram(waits_ms: list[float]) -> str:
    labels = [f"<{WAIT_EDGES_MS[0]:g}"]
    labels += [f"{lo:g}-{hi:g}" for lo, hi in zip(WAIT_EDGES_MS, WAIT_EDGES_MS[1:])]
    labels += [f">{WAIT_EDGES_MS[-1]:g}"]
    counts = [0] * len(labels)
    for w in waits_ms:
        counts[sum(w >= edge for edge in WAIT_EDGES_MS)] += 1
    n = max(len(waits_ms), 1)
    return "  ".join(f"{label}: {100 * c / n:3.0f}%" for label, c in zip(labels, counts))


def run(client: TrainClient, args, stats: Stats) -> None:
    prev_action = ActionButtons.NONE  # Sent after the previous frame
    prev_frame_id = None
    trial: Trial | None = None
    pending: list[tuple[ActionButtons, int]] = []  # (button, last tick it may show up in action_pressed)
    t_sent = None
    t_start = t_report = time.perf_counter()
    report_ticks, report_waits = 0, []

    print(f"Reporting every {args.report:g} s. Wait = ms from sending an action to receiving the next frame.")
    while True:
        f, _ = client.receive_frame()
        now = time.perf_counter()
        tick = stats.ticks

        if t_sent is not None:
            wait = (now - t_sent) * 1000
            stats.waits_ms.append(wait)
            report_waits.append(wait)
            for button in BUTTONS:
                sent, echoed = bool(prev_action & button), bool(f.action_held & button)
                stats.sent[button] += sent
                stats.echoed[button] += sent and echoed
                stats.spurious[button] += echoed and not sent
        if prev_frame_id is not None and f.frame_id != prev_frame_id + 1:
            stats.frame_gaps += 1
        prev_frame_id = f.frame_id

        still_pending = []
        for button, deadline in pending:
            if f.action_pressed & button:
                stats.presses_seen[button] += 1
            elif tick < deadline:
                still_pending.append((button, deadline))
        pending = still_pending

        if trial is not None:
            trial.update(tick, f)
        for name, (start, _, can_flag) in TRIALS.items():
            if tick % CYCLE == start:
                if trial is not None:
                    stats.trials.append(trial)
                trial = Trial(name, tick, f.knight_y, eligible=bool(f.knight_flags & can_flag))

        done = f.is_done != EpisodeStatus.IN_PROGRESS
        action = ActionButtons.NONE if done else scheduled_action(tick, args.press_ticks, args.jump_ticks)
        for button in BUTTONS:
            if action & button and not prev_action & button:
                stats.presses[button] += 1
                pending.append((button, tick + PRESS_WINDOW))

        if args.delay_ms and not done:
            time.sleep(args.delay_ms / 1000)
        client.send_action(tick, action)
        t_sent = time.perf_counter()
        prev_action = action
        stats.ticks += 1
        report_ticks += 1

        if done:
            print(f"Fight ended: {f.is_done.name}")
            return

        if now - t_report >= args.report:
            rate = report_ticks / (now - t_report)
            print(f"[{now - t_start:6.1f} s] {rate:5.1f} ticks/s = {rate * FRAME_DT:4.2f}x real time | "
                  f"wait {wait_histogram(report_waits)} | max {max(report_waits, default=0):6.1f} ms")
            t_report, report_ticks, report_waits = now, 0, []


def print_summary(stats: Stats, elapsed: float) -> None:
    if stats.ticks < 2:
        print("No frames received.")
        return
    rate = stats.ticks / elapsed
    print(f"\n=== {stats.ticks} ticks in {elapsed:.1f} s: {rate:.1f} ticks/s = {rate * FRAME_DT:.2f}x real time")
    print(f"Frame id gaps: {stats.frame_gaps}")
    waits = sorted(stats.waits_ms)
    print(f"Wait: {wait_histogram(waits)}")
    print(f"      median {statistics.median(waits):.2f} ms, 99th percentile {waits[int(0.99 * (len(waits) - 1))]:.2f} ms, "
          f"max {waits[-1]:.1f} ms")

    print("\nHeld echo (frame t+1 action_held vs the action sent after frame t):")
    for b in BUTTONS:
        n = stats.sent[b]
        share = f"{100 * stats.echoed[b] / n:5.1f}%" if n else "    -"
        print(f"  {b.name.lower():<7} sent on {n:5d} ticks, echoed {share}, echoed without being sent: {stats.spurious[b]}")

    print(f"\nPresses seen by the game (in action_pressed within {PRESS_WINDOW} ticks of a new press):")
    for b in BUTTONS:
        print(f"  {b.name.lower():<7} {stats.presses_seen[b]}/{stats.presses[b]}")

    print("\nTrials (counted when the knight could act and wasn't hit):")
    for name in TRIALS:
        trials = [t for t in stats.trials if t.name == name]
        clean = [t for t in trials if t.eligible and not t.hit]
        ok = [t for t in clean if t.effect_tick is not None]
        line = f"  {name:<7} worked {len(ok)}/{len(clean)}"
        if ok:
            latencies = [t.effect_tick - t.start_tick for t in ok]
            line += f", latency median {statistics.median(latencies):g} ticks (max {max(latencies)})"
        if name == "jump" and ok:
            rises = [t.max_rise for t in ok]
            line += f", rise median {statistics.median(rises):.2f} (min {min(rises):.2f}, max {max(rises):.2f})"
        line += f" | skipped: {sum(not t.eligible for t in trials)} couldn't act, " \
                f"{sum(t.eligible and t.hit for t in trials)} hit"
        print(line)


def main():
    parser = argparse.ArgumentParser(description="Measure TrainMod's game speed and whether injected buttons work.")
    parser.add_argument("--delay-ms", type=float, default=0.0, help="Sleep this long before answering each frame")
    parser.add_argument("--press-ticks", type=int, default=2, help="Ticks attack and dash are held per press")
    parser.add_argument("--jump-ticks", type=int, default=18, help="Ticks jump is held")
    parser.add_argument("--report", type=float, default=2.0, help="Seconds between progress lines")
    args = parser.parse_args()

    client = TrainClient()
    stats = Stats()
    t_start = None
    try:
        client.connect()
        t_start = time.perf_counter()
        run(client, args, stats)
    except KeyboardInterrupt:
        print("\n[Ctrl+C] Stopping probe...")
    except ConnectionError as e:
        print(f"\n[Connection Closed] {e}")
    finally:
        client.close()
        if t_start is not None:
            print_summary(stats, time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
