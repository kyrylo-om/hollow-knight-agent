#!/usr/bin/env python3
"""
Behavioral cloning on preprocessed recordings (train.npz / val.npz from dataset/preprocess.py).

The policy (policy/model.py) is trained on targets taken from label_held_frac:
  - Jump, Attack, Dash: yes = held for at least HOLD_THRESHOLD of the window
  - QuickCast: yes = pressed in the window (from label_pressed), as a tap is often shorter than that
  - horizontal: none / left / right, vertical: none / up / down

Usage:
    hk-bc-train --data gruz_mother --out bc_gruz_01   # data/processed/gruz_mother -> data/models/bc_gruz_01

Writes a model folder (policy/checkpoint.py: policy.pt and a copy of preprocessor.json) plus metrics.json to --out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from game.protocol import ActionButtons
from paths import MODELS_DIR, PROCESSED_DIR, find, inside
from policy.actions import AXES, BUTTONS
from policy.checkpoint import POLICY_FILE, PREPROCESSOR_FILE, save_policy
from policy.model import Policy, policy_input

HOLD_THRESHOLD = 0.5  # Fraction of the decision window a button must be held to count as held


def _col(flag: ActionButtons) -> int:
    """Column of a button in label_held_frac (bit order)."""
    return int(flag).bit_length() - 1


# =============================================================================
# Targets and loss
# =============================================================================


def make_targets(held_frac: np.ndarray, pressed: np.ndarray) -> dict[str, np.ndarray]:
    """(N, 8) label_held_frac and label_pressed -> button targets (N, 4) float and one (N,) class index per axis."""
    buttons = held_frac[:, [_col(b) for b in BUTTONS]] >= HOLD_THRESHOLD
    buttons[:, BUTTONS.index(ActionButtons.QUICK_CAST)] = pressed[:, _col(ActionButtons.QUICK_CAST)]
    targets = {"buttons": buttons.astype(np.float32)}
    for axis, (first, second) in AXES.items():
        a, b = held_frac[:, _col(first)], held_frac[:, _col(second)]
        classes = np.zeros(len(held_frac), dtype=np.int64)
        classes[(a >= HOLD_THRESHOLD) & (a > b)] = 1
        classes[(b >= HOLD_THRESHOLD) & (b > a)] = 2  # Both held equally long counts as neither
        targets[axis] = classes
    return targets


def bc_loss(outputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(outputs["buttons"], targets["buttons"])
    for axis in AXES:
        loss = loss + F.cross_entropy(outputs[axis], targets[axis])
    return loss


# =============================================================================
# Data and metrics
# =============================================================================


def load_split(
    path: Path, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]] | None:
    """(inputs, targets) of one .npz split, or None when the split is empty. inputs: Policy.forward's arguments."""
    data = np.load(path)
    if not data.files:
        return None
    inputs = tuple(torch.from_numpy(part).to(device) for part in policy_input(data))
    targets = {key: torch.from_numpy(value).to(device) for key, value in make_targets(data["label_held_frac"], data["label_pressed"]).items()}
    return inputs, targets


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


@torch.no_grad()
def evaluate(model: Policy, inputs: tuple[torch.Tensor, ...], targets: dict[str, torch.Tensor]) -> dict:
    """Loss, per-button precision/recall/accuracy and per-axis accuracy against the majority-class baseline."""
    model.eval()
    outputs = model(*inputs)
    metrics: dict = {"loss": bc_loss(outputs, targets).item(), "steps": len(inputs[0])}

    predicted = outputs["buttons"] > 0
    actual = targets["buttons"] > 0.5
    for i, button in enumerate(BUTTONS):
        p, a = predicted[:, i], actual[:, i]
        tp = (p & a).sum().item()
        metrics[button.name.lower()] = {
            "base_rate": a.float().mean().item(),
            "precision": _ratio(tp, p.sum().item()),
            "recall": _ratio(tp, a.sum().item()),
            "accuracy": (p == a).float().mean().item(),
        }

    for axis in AXES:
        predicted_class = outputs[axis].argmax(dim=-1)
        actual_class = targets[axis]
        counts = torch.bincount(actual_class, minlength=3)
        metrics[axis] = {
            "accuracy": (predicted_class == actual_class).float().mean().item(),
            "majority_baseline": (counts.max() / len(actual_class)).item(),
            "class_rate": (counts / len(actual_class)).tolist(),
            "class_recall": [
                _ratio(((predicted_class == c) & (actual_class == c)).sum().item(), counts[c].item())
                for c in range(3)
            ],
        }
    return metrics


def _fmt(value: float | None) -> str:
    return "  -  " if value is None else f"{value:.3f}"


def print_metrics(name: str, m: dict) -> None:
    print(f"\n{name}: {m['steps']} steps, loss {m['loss']:.4f}")
    print(f"  {'button':<10} {'rate':>6} {'prec':>6} {'recall':>6} {'acc':>6}")
    for button in BUTTONS:
        b = m[button.name.lower()]
        print(f"  {button.name.lower():<10} {_fmt(b['base_rate']):>6} {_fmt(b['precision']):>6} "
              f"{_fmt(b['recall']):>6} {_fmt(b['accuracy']):>6}")
    for axis, (first, second) in AXES.items():
        a = m[axis]
        recalls = ", ".join(
            f"{label} {_fmt(r)}" for label, r in zip(("none", first.name.lower(), second.name.lower()), a["class_recall"])
        )
        print(f"  {axis}: accuracy {a['accuracy']:.3f} (majority baseline {a['majority_baseline']:.3f}); "
              f"recall {recalls}")


# =============================================================================
# Training
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Train a behavioral cloning policy on dataset/preprocess.py output.")
    parser.add_argument("--data", type=find(PROCESSED_DIR), required=True,
                        help="Folder with train.npz, val.npz, preprocessor.json, or its name in data/processed/")
    parser.add_argument("--out", type=inside(MODELS_DIR), required=True,
                        help="Output folder, or a name for a folder in data/models/")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 256], help="Hidden layer widths")
    parser.add_argument("--entity-hidden", type=int, nargs="+", default=[64, 64],
                        help="Layer widths of the per-entity encoder (DeepSets phi)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = load_split(args.data / "train.npz", device)
    assert train is not None, f"{args.data / 'train.npz'} is empty"
    val = load_split(args.data / "val.npz", device)
    if val is None:
        print("val.npz is empty: keeping the last epoch instead of the best validation epoch")
    x_train, y_train = train
    n_train = len(x_train[0])

    model = Policy(x_train[0].shape[1], x_train[1].shape[2], args.hidden, args.entity_hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    history = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_train, generator=generator).to(device)
        total = 0.0
        for batch in order.split(args.batch_size):
            loss = bc_loss(model(*(x[batch] for x in x_train)), {key: y[batch] for key, y in y_train.items()})
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        record = {"epoch": epoch, "train_loss": total / n_train}
        if val is not None:
            record["val_loss"] = evaluate(model, *val)["loss"]
        history.append(record)

        score = record.get("val_loss", 0.0)  # Without val, every epoch replaces the previous one
        if score <= best_loss:
            best_loss, best_epoch = score, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == args.epochs:
            val_text = f", val {record['val_loss']:.4f}" if val is not None else ""
            print(f"epoch {epoch:4d}: train {record['train_loss']:.4f}{val_text}")

    model.load_state_dict(best_state)
    metrics = {"best_epoch": best_epoch, "train": evaluate(model, *train)}
    if val is not None:
        metrics["val"] = evaluate(model, *val)

    print(f"\nKept epoch {best_epoch}")
    print_metrics("train", metrics["train"])
    if val is not None:
        print_metrics("val", metrics["val"])

    save_policy(args.out, model, args.data / PREPROCESSOR_FILE, hold_threshold=HOLD_THRESHOLD)
    run_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.out / "metrics.json").write_text(json.dumps({"args": run_args, **metrics, "history": history}, indent=2))
    print(f"\nSaved {POLICY_FILE}, {PREPROCESSOR_FILE} and metrics.json -> {args.out}")


if __name__ == "__main__":
    main()
