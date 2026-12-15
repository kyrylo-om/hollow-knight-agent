"""Results figures: BC vs BC+PPO vs human, and the PPO training curve.

Reads only files that already exist: fights.csv of hk-run evaluations and of hk-ppo-train runs, and the human
recordings. A source for --bc and --ppo is a folder with a fights.csv (an hk-run evaluation, or a training run);
FOLDER:A-B keeps only iterations A to B of a training run. Several sources are pooled. ABORTED fights (cut off) are
left out of every statistic, as hk-run does, and counted in results.md.

Writes to --out:
  comparison.png      win rate (95% Wilson interval), hits taken per fight and fight time in wins (95% bootstrap
                      interval), for BC, BC+PPO and human
  training_curve.png  rolling win rate and hits taken against training hours, with BC's level as a line
  hits_histogram.png  share of fights by hits taken, BC vs BC+PPO
  results.md          the numbers behind the figures
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from game.protocol import FRAME_DT, EpisodeReader
from paths import DATA_DIR, RECORDINGS_DIR, RUNS_DIR, find

WIN = "BOSS_DEFEATED"
Z95 = 1.959964

# Categorical slots 1-3 of the dataviz reference palette (validated together, light surface); one color per group
COLORS = {"BC": "#257de0", "BC+PPO": "#f47230", "Human": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def load_fights(spec: str) -> list[dict]:
    """Fights of one source: FOLDER or FOLDER:A-B (iterations A to B of a training run)."""
    m = re.fullmatch(r"(.+):(\d+)-(\d+)", spec)
    folder = find(RUNS_DIR)(m[1] if m else spec)
    with open(folder / "fights.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if m:
        rows = [r for r in rows if int(m[2]) <= int(r["iteration"]) <= int(m[3])]
    return rows


def load_recordings(patterns: list[Path]) -> list[dict]:
    """Human fights, with hk-run's columns: outcome, seconds, hits_taken (ticks on which the knight's HP dropped)."""
    files = sorted({f for p in patterns for f in (p.glob("*.bin") if p.is_dir() else p.parent.glob(p.name))})
    rows = []
    for path in files:
        _, frames = EpisodeReader.read_file(str(path))
        hp = [f.header.knight_hp for f in frames]
        rows.append({
            "outcome": frames[-1].header.is_done.name,
            "seconds": (frames[-1].header.frame_id - frames[0].header.frame_id) * FRAME_DT,
            "hits_taken": sum(b < a for a, b in zip(hp, hp[1:])),
        })
    return rows


def finished(fights: list[dict]) -> list[dict]:
    return [f for f in fights if f["outcome"] != "ABORTED"]


def wilson(wins: int, n: int) -> tuple[float, float]:
    centre = (wins + Z95**2 / 2) / (n + Z95**2)
    half = Z95 * np.sqrt(wins * (n - wins) / n + Z95**2 / 4) / (n + Z95**2)
    return centre - half, centre + half


def mean_ci(values: list[float], rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap interval; NaNs when there are no values."""
    if not values:
        return np.nan, np.nan, np.nan
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, size=(10_000, len(v))).mean(axis=1)
    return v.mean(), *np.percentile(means, [2.5, 97.5])


def summarize(fights: list[dict], rng: np.random.Generator) -> dict:
    cut_off = sum(f["outcome"] == "ABORTED" for f in fights)
    fights = finished(fights)
    wins = [f for f in fights if f["outcome"] == WIN]
    return {
        "n": len(fights),
        "cut_off": cut_off,
        "wins": len(wins),
        "win_rate": (len(wins) / len(fights), *wilson(len(wins), len(fights))),
        "hits": mean_ci([int(f["hits_taken"]) for f in fights], rng),
        "win_seconds": mean_ci([float(f["seconds"]) for f in wins], rng),
    }


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_comparison(stats: dict[str, dict], path: Path):
    panels = [("win_rate", "Win rate", 100, "{:.0f}%"),
              ("hits", "Hits taken per fight", 1, "{:.1f}"),
              ("win_seconds", "Fight time in wins (s)", 1, "{:.0f}")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    names = list(stats)
    x = np.arange(len(names))
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        style_axes(ax)
        values = np.array([stats[g][key] for g in names], dtype=float) * scale
        mean, low, high = values.T
        ok = ~np.isnan(mean)
        ax.bar(x[ok], mean[ok], width=0.6, color=[COLORS[g] for g, k in zip(names, ok) if k])
        ax.errorbar(x[ok], mean[ok], yerr=[mean[ok] - low[ok], high[ok] - mean[ok]],
                    fmt="none", ecolor=TEXT, elinewidth=1.5, capsize=5)
        top = np.nanmax(high) if ok.any() else 1
        for i in range(len(names)):
            if ok[i]:
                ax.text(x[i], high[i] + top * 0.03, fmt.format(mean[i]), ha="center", va="bottom", color=TEXT)
            else:
                ax.text(x[i], top * 0.03, "no wins", ha="center", va="bottom", color=TEXT_2)
        ax.set_ylim(0, top * 1.18)
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_xticks(x, [f"{g}\nn={stats[g]['wins'] if key == 'win_seconds' else stats[g]['n']}" for g in names])
        ax.set_title(title, color=TEXT, loc="left")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    fig.text(0.01, 0.01, "Error bars: 95% interval (Wilson for win rate, bootstrap for means). "
             "n = fights (wins for fight time).", color=TEXT_2, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_training(train: list[dict], bc: dict, window: int, path: Path):
    hours = np.array([float(r["wall_hours"]) for r in train])
    won = np.array([r["outcome"] == WIN for r in train], dtype=float)
    hits = np.array([int(r["hits_taken"]) for r in train], dtype=float)
    kernel = np.ones(window) / window
    x = hours[window - 1:]
    rows = [(np.convolve(won, kernel, "valid") * 100, bc["win_rate"][0] * 100, "Win rate", "{:.0f}%"),
            (np.convolve(hits, kernel, "valid"), bc["hits"][0], "Hits taken per fight", "{:.1f}")]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    for ax, (y, bc_level, title, fmt) in zip(axes, rows):
        style_axes(ax)
        ax.plot(x, y, color=COLORS["BC+PPO"], linewidth=2)
        ax.axhline(bc_level, color=COLORS["BC"], linewidth=2, linestyle=(0, (5, 3)), zorder=1)
        ax.text(x[-1], bc_level, f"BC: {fmt.format(bc_level)}", ha="right",
                va="bottom" if bc_level < np.nanmax(y) / 2 else "top", color=TEXT)
        ax.text(x[-1], y[-1], f" BC+PPO: {fmt.format(y[-1])}", ha="left", va="center", color=TEXT)
        ax.set_title(f"{title} (rolling mean over {window} training fights)", color=TEXT, loc="left")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    axes[0].set_ylim(-3, 103)
    axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel("Training time (hours)", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_histogram(groups: dict[str, list[dict]], path: Path):
    counts = {g: np.bincount([int(f["hits_taken"]) for f in fights]) for g, fights in groups.items()}
    bins = np.arange(max(len(c) for c in counts.values()))
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    style_axes(ax)
    for i, (g, c) in enumerate(counts.items()):
        share = np.pad(c, (0, len(bins) - len(c))) / c.sum() * 100
        xs = bins + (i - (len(groups) - 1) / 2) * width
        ax.bar(xs, share, width=width * 0.92, color=COLORS[g], label=f"{g} (n={c.sum()})")
        for xv, s in zip(xs, share):
            if s > 0:
                ax.text(xv, s + 1, f"{s:.0f}%", ha="center", va="bottom", color=TEXT, fontsize=10)
    # Name the bin that means death, when the data shows one (fights end at a fixed number of hits)
    fights = [f for g in groups.values() for f in g]
    died = {int(f["hits_taken"]) for f in fights if f["outcome"] != WIN}
    won = {int(f["hits_taken"]) for f in fights if f["outcome"] == WIN}
    ax.set_xticks(bins, [f"{b}\n(died)" if died == {b} and b not in won else str(b) for b in bins])
    ax.set_xlabel("Hits taken in the fight", color=TEXT)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.set_title("Share of fights", color=TEXT, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def results_table(stats: dict[str, dict], sources: dict[str, list[str]]) -> str:
    def interval(v, scale=1, fmt="{:.1f}"):
        mean, low, high = (np.array(v) * scale).tolist()
        return "–" if np.isnan(mean) else f"{fmt.format(mean)} [{fmt.format(low)}, {fmt.format(high)}]"

    lines = ["| | Fights | Cut off (left out) | Wins | Win rate, % [95% CI] | Hits taken per fight [95% CI] | Fight time in wins, s [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for g, s in stats.items():
        lines.append(f"| {g} | {s['n']} | {s['cut_off']} | {s['wins']} | {interval(s['win_rate'], 100, '{:.0f}')} | "
                     f"{interval(s['hits'])} | {interval(s['win_seconds'])} |")
    lines += ["", "Sources:"] + [f"- {g}: {', '.join(src)}" for g, src in sources.items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bc", nargs="+", required=True, help="BC fights: run folders, or FOLDER:A-B for iterations A to B of a training run")
    parser.add_argument("--ppo", nargs="+", required=True, help="BC+PPO fights, same forms as --bc")
    parser.add_argument("--human", nargs="+", required=True, type=find(RECORDINGS_DIR),
                        help="Human recordings: .bin files, folders or glob patterns; bare names are looked up in data/recordings/")
    parser.add_argument("--train", required=True, help="PPO training run folder (with fights.csv) for the training curve")
    parser.add_argument("--window", type=int, default=50, help="Rolling window of the training curve, in fights")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "figures", help="Output folder (default data/figures)")
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14})
    rng = np.random.default_rng(0)
    groups = {"BC": [f for s in args.bc for f in load_fights(s)],
              "BC+PPO": [f for s in args.ppo for f in load_fights(s)],
              "Human": load_recordings(args.human)}
    stats = {g: summarize(fights, rng) for g, fights in groups.items()}
    sources = {"BC": args.bc, "BC+PPO": args.ppo, "Human": [str(p) for p in args.human]}

    args.out.mkdir(parents=True, exist_ok=True)
    plot_comparison(stats, args.out / "comparison.png")
    plot_training(finished(load_fights(args.train)), stats["BC"], args.window, args.out / "training_curve.png")
    plot_histogram({g: finished(groups[g]) for g in ("BC", "BC+PPO")}, args.out / "hits_histogram.png")
    table = results_table(stats, sources)
    (args.out / "results.md").write_text(table)
    print(table)
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
