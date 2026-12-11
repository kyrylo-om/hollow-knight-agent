"""
Run folders: what any training stage writes and what run.py and later stages read.

A run folder holds policy.pt (the policy's weights and constructor arguments) and preprocessor.json (the feature
scaling the policy was trained with). A stage may add its own files next to them, e.g. PPO's critic and optimizer
state; readers of the policy ignore them. A stage that continues from another run (PPO from BC) copies that run's
preprocessor.json unchanged: refitting the scaler would shift every input the policy learned on.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from dataset.preprocess import Preprocessor
from policy.actions import AXES, BUTTONS
from policy.model import POLICY_INPUTS, Policy

POLICY_FILE = "policy.pt"
PREPROCESSOR_FILE = "preprocessor.json"


def save_policy(run_dir: Path, policy: Policy, preprocessor_json: Path, **extra) -> None:
    """Writes policy.pt and a copy of preprocessor_json to run_dir. extra: stage-specific values stored with them."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in policy.state_dict().items()},
            **policy.config(),
            "inputs": list(POLICY_INPUTS),
            "buttons": [b.name for b in BUTTONS],
            "axes": {axis: ["NONE", first.name, second.name] for axis, (first, second) in AXES.items()},
            **extra,
        },
        run_dir / POLICY_FILE,
    )
    target = run_dir / PREPROCESSOR_FILE
    if Path(preprocessor_json).resolve() != target.resolve():
        shutil.copy(preprocessor_json, target)


def load_policy(run_dir: Path) -> Policy:
    """Rebuilds the policy of a run folder, in eval mode on the CPU."""
    checkpoint = torch.load(Path(run_dir) / POLICY_FILE, map_location="cpu", weights_only=True)
    policy = Policy(checkpoint["input_dim"], checkpoint["hidden"])
    policy.load_state_dict(checkpoint["state_dict"])
    return policy.eval()


def load_preprocessor(run_dir: Path) -> Preprocessor:
    return Preprocessor.load(Path(run_dir) / PREPROCESSOR_FILE)
