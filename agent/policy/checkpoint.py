"""
Model folders: what any training stage writes and what run.py and later stages read.

A model folder (data/models/<name>/) holds policy.pt (the policy's weights and constructor arguments) and
preprocessor.json (the feature scaling the policy was trained with). A stage may add its own files next to them, e.g.
PPO's critic and optimizer state; readers of the policy ignore them. A stage that continues from another model (PPO
from BC) copies that model's preprocessor.json unchanged: refitting the scaler would shift every input the policy
learned on.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from dataset.preprocess import Preprocessor
from policy.actions import AXES, output_layout
from policy.model import POLICY_INPUTS, Policy

POLICY_FILE = "policy.pt"
PREPROCESSOR_FILE = "preprocessor.json"


def save_policy(model_dir: Path, policy: Policy, preprocessor_json: Path, **extra) -> None:
    """Writes policy.pt and a copy of preprocessor_json to model_dir. extra: stage-specific values stored with them."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in policy.state_dict().items()},
            **policy.config(),
            "inputs": list(POLICY_INPUTS),
            "buttons": output_layout()["buttons"],
            "axes": {axis: output_layout()[axis] for axis in AXES},
            **extra,
        },
        model_dir / POLICY_FILE,
    )
    target = model_dir / PREPROCESSOR_FILE
    if Path(preprocessor_json).resolve() != target.resolve():
        shutil.copy(preprocessor_json, target)


def load_policy(model_dir: Path) -> Policy:
    """Rebuilds the policy of a model folder, in eval mode on the CPU."""
    checkpoint = torch.load(Path(model_dir) / POLICY_FILE, map_location="cpu", weights_only=True)
    policy = Policy(
        checkpoint["input_dim"], checkpoint["entity_dim"], checkpoint["hidden"], checkpoint["entity_hidden"]
    )
    policy.load_state_dict(checkpoint["state_dict"])
    return policy.eval()


def load_preprocessor(model_dir: Path) -> Preprocessor:
    return Preprocessor.load(Path(model_dir) / PREPROCESSOR_FILE)
