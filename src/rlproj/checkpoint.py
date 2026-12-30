"""Atomically save state dictionaries and retain the most recent checkpoints."""
import os
import tempfile
from pathlib import Path

import torch


def save_checkpoint(state: dict, directory: str | Path, step: int, keep: int = 2) -> Path:
    if keep < 1 or step < 0:
        raise ValueError("keep must be positive and step must be nonnegative")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"step_{step:012d}.pt"
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    for old in sorted(directory.glob("step_*.pt"))[:-keep]:
        old.unlink()
    return destination


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=True)
