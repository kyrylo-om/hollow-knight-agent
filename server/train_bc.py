#!/usr/bin/env python3
"""
Behavioral cloning on preprocessed recordings (train.npz / val.npz from preprocess.py).

Policy input: obs_knight, obs_boss and obs_fsm, concatenated. obs_critic_extra is never used.
Policy output, with targets taken from label_held_frac (CastFocus is not used: no focus or spells):
  - Jump, Attack, Dash: one yes/no each; yes = held for at least HOLD_THRESHOLD of the window
  - horizontal: none / left / right, vertical: none / up / down

Usage:
    python train_bc.py --data data/gruz_mother --out runs/bc_gruz_01

Writes policy.pt (weights and output layout), a copy of preprocessor.json and metrics.json to --out.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from protocol import ActionButtons

POLICY_INPUTS = ("obs_knight", "obs_boss", "obs_fsm")
HOLD_THRESHOLD = 0.5  # Fraction of the decision window a button must be held to count as held
BUTTONS = (ActionButtons.JUMP, ActionButtons.ATTACK, ActionButtons.DASH)
AXES = {  # Classes: 0 = neither, 1 = first button, 2 = second button
    "horizontal": (ActionButtons.LEFT, ActionButtons.RIGHT),
    "vertical": (ActionButtons.UP, ActionButtons.DOWN),
}


def _col(flag: ActionButtons) -> int:
    """Column of a button in label_held_frac (bit order)."""
    return int(flag).bit_length() - 1


# =============================================================================
# Inputs, targets and actions
# =============================================================================


def policy_input(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Policy input from preprocessor arrays: (N, D) for a dataset, (D,) for one transform_frame result."""
    return np.concatenate([obs[key] for key in POLICY_INPUTS], axis=-1).astype(np.float32)


def make_targets(held_frac: np.ndarray) -> dict[str, np.ndarray]:
    """(N, 8) label_held_frac -> button targets (N, 3) float and one (N,) class index per axis."""
    targets = {"buttons": (held_frac[:, [_col(b) for b in BUTTONS]] >= HOLD_THRESHOLD).astype(np.float32)}
    for axis, (first, second) in AXES.items():
        a, b = held_frac[:, _col(first)], held_frac[:, _col(second)]
        classes = np.zeros(len(held_frac), dtype=np.int64)
        classes[(a >= HOLD_THRESHOLD) & (a > b)] = 1
        classes[(b >= HOLD_THRESHOLD) & (b > a)] = 2  # Both held equally long counts as neither
        targets[axis] = classes
    return targets


def to_action_held(outputs: dict[str, torch.Tensor]) -> np.ndarray:
    """Policy outputs -> (N,) uint8 ActionButtons bitmasks of the most likely action (ActionPacket.action_held)."""
    held = np.zeros(len(outputs["buttons"]), dtype=np.uint8)
    pressed = (outputs["buttons"] > 0).cpu().numpy()  # logit > 0 <=> probability > 0.5
    for i, button in enumerate(BUTTONS):
        held[pressed[:, i]] |= int(button)
    for axis, flags in AXES.items():
        classes = outputs[axis].argmax(dim=-1).cpu().numpy()
        for c, button in enumerate(flags, start=1):
            held[classes == c] |= int(button)
    return held


# =============================================================================
# Model
# =============================================================================


class BCPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        width = input_dim
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.body = nn.Sequential(*layers)
        self.buttons = nn.Linear(width, len(BUTTONS))
        self.axes = nn.ModuleDict({axis: nn.Linear(width, 3) for axis in AXES})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits: buttons (N, 3), and (N, 3) per axis."""
        z = self.body(x)
        return {"buttons": self.buttons(z), **{axis: head(z) for axis, head in self.axes.items()}}


def bc_loss(outputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(outputs["buttons"], targets["buttons"])
    for axis in AXES:
        loss = loss + F.cross_entropy(outputs[axis], targets[axis])
    return loss


def load_policy(path) -> BCPolicy:
    """Rebuilds a trained policy from policy.pt, in eval mode on the CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = BCPolicy(checkpoint["input_dim"], checkpoint["hidden"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


# =============================================================================
# Data and metrics
# =============================================================================


def load_split(path: Path, device: torch.device) -> tuple[torch.Tensor, dict[str, torch.Tensor]] | None:
    """(inputs, targets) of one .npz split, or None when the split is empty."""
    data = np.load(path)
    if not data.files:
        return None
    x = torch.from_numpy(policy_input(data)).to(device)
    targets = {key: torch.from_numpy(value).to(device) for key, value in make_targets(data["label_held_frac"]).items()}
    return x, targets


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


@torch.no_grad()
def evaluate(model: BCPolicy, x: torch.Tensor, targets: dict[str, torch.Tensor]) -> dict:
    """Loss, per-button precision/recall/accuracy and per-axis accuracy against the majority-class baseline."""
    model.eval()
    outputs = model(x)
    metrics: dict = {"loss": bc_loss(outputs, targets).item(), "steps": len(x)}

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
    print(f"  {'button':<8} {'rate':>6} {'prec':>6} {'recall':>6} {'acc':>6}")
    for button in BUTTONS:
        b = m[button.name.lower()]
        print(f"  {button.name.lower():<8} {_fmt(b['base_rate']):>6} {_fmt(b['precision']):>6} "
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
    parser = argparse.ArgumentParser(description="Train a behavioral cloning policy on preprocess.py output.")
    parser.add_argument("--data", type=Path, required=True, help="Folder with train.npz, val.npz, preprocessor.json")
    parser.add_argument("--out", type=Path, required=True, help="Output folder")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 256], help="Hidden layer widths")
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

    model = BCPolicy(x_train.shape[1], args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    history = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator).to(device)
        total = 0.0
        for batch in order.split(args.batch_size):
            loss = bc_loss(model(x_train[batch]), {key: y[batch] for key, y in y_train.items()})
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        record = {"epoch": epoch, "train_loss": total / len(x_train)}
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

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {key: value.cpu() for key, value in best_state.items()},
            "input_dim": x_train.shape[1],
            "hidden": args.hidden,
            "inputs": list(POLICY_INPUTS),
            "buttons": [b.name for b in BUTTONS],
            "axes": {axis: ["NONE", first.name, second.name] for axis, (first, second) in AXES.items()},
            "hold_threshold": HOLD_THRESHOLD,
        },
        args.out / "policy.pt",
    )
    shutil.copy(args.data / "preprocessor.json", args.out / "preprocessor.json")
    run_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.out / "metrics.json").write_text(json.dumps({"args": run_args, **metrics, "history": history}, indent=2))
    print(f"\nSaved policy.pt, preprocessor.json and metrics.json -> {args.out}")


if __name__ == "__main__":
    main()
