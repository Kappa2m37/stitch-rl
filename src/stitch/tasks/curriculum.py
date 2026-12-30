"""Automatic curriculum: distance of the goal in AntMaze, kind of start state in Arena."""
from collections import deque

import numpy as np


class Curriculum:
    """Levels of growing difficulty; the next one opens when the policy masters the newest open one."""

    def __init__(self, config, lowest, newest, highest):
        self.config, self.lowest, self.newest, self.highest = config, lowest, newest, highest
        self.results = deque(maxlen=config.frontier_window)  # of the newest level

    def draw(self, rng):
        """The newest level with probability `frontier_probability`, otherwise any easier one."""
        if self.newest == self.lowest or rng.random() < self.config.frontier_probability:
            return self.newest
        return int(rng.integers(self.lowest, self.newest))

    def record(self, level, success):
        """Report a finished episode."""
        if level != self.newest:
            return
        self.results.append(success)
        mastered = (len(self.results) >= self.config.frontier_trials
                    and np.mean(self.results) >= self.config.frontier_success)
        if mastered and self.newest < self.highest:
            self.newest += 1
            self.results.clear()
