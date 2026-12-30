"""Ring buffer of skill transitions."""
import numpy as np
import torch


class Replay:
    def __init__(self, capacity, observation_size, device):
        self.capacity, self.device = capacity, device
        self.columns = (
            np.zeros((capacity, observation_size), np.float32),  # observation before the skill
            np.zeros(capacity, np.int64),                        # skill
            np.zeros(capacity, np.float32),                      # reward of the whole skill
            np.zeros((capacity, observation_size), np.float32),  # observation after the skill
            np.zeros(capacity, np.float32),                      # discount of the value after the skill
        )
        self.next, self.size = 0, 0

    def __len__(self):
        return self.size

    def add(self, *transitions):
        for transition in transitions:
            for column, value in zip(self.columns, transition):
                column[self.next] = value
            self.next = (self.next + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, count, rng):
        rows = rng.integers(0, self.size, count)
        return [torch.as_tensor(column[rows], device=self.device) for column in self.columns]
