import random

import numpy as np
import torch

from rlproj.seeding import env_seed, eval_seed, seed_all


def test_rng_reproducibility_and_streams():
    seed_all(123)
    first = (random.random(), float(np.random.random()), float(torch.rand(1)))
    seed_all(123)
    assert first == (random.random(), float(np.random.random()), float(torch.rand(1)))
    assert env_seed(7, 0) == env_seed(7, 0)
    assert len({env_seed(7, 0), env_seed(7, 1), eval_seed(7, 0)}) == 3
