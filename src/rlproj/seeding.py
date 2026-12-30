"""Seed independent training and evaluation streams."""
import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def env_seed(seed: int, index: int = 0) -> int:
    return int(np.random.SeedSequence([seed, 0, index]).generate_state(1)[0])


def eval_seed(seed_base: int, index: int = 0) -> int:
    return int(np.random.SeedSequence([seed_base, 1, index]).generate_state(1)[0])
