"""Locations in data/ and argparse types that look names up there.

A bare name (no "/") on the command line means a file or folder in data/: `--model false_knight1` is
data/models/false_knight1. Anything with a "/" is an ordinary path.
"""

from __future__ import annotations

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RECORDINGS_DIR = DATA_DIR / "recordings"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
RUNS_DIR = DATA_DIR / "runs"


def find(*folders: Path):
    """Type for an input: a path that exists, else a bare name in the first of folders that has it."""
    def resolve(value: str) -> Path:
        path = Path(value)
        if path.exists() or "/" in value:
            return path
        return next((f / value for f in folders if (f / value).exists()), folders[0] / value)
    return resolve


def inside(folder: Path):
    """Type for an output: a bare name is a folder in folder."""
    def resolve(value: str) -> Path:
        return Path(value) if "/" in value else folder / value
    return resolve
