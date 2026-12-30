"""OGBench tasks with one fixed goal (point maze, cube, scene).

The simulator pays minus the number of conditions that are not met yet, at every step until the goal.
There is no shaping, no curriculum and no hindsight.
"""
import numpy as np

from .base import Step, Transition, discount_of


class Task:
    cases = ("task",)

    def __init__(self, config, library, training):
        import ogbench

        if config.rl.hindsight:
            raise ValueError("This task has no other goals to learn from: use rl.hindsight=0")
        name = config.demos.dataset.replace("-v0", f"-singletask-task{config.task.task_id}-v0")
        self.env = ogbench.make_env_and_datasets(name, env_only=True)
        self.config, self.skills = config, library.actions
        self.observation_size = self.env.observation_space.shape[0]
        self.seed = config.rl.seed

    def reset(self, rng):
        """The start noise comes from the simulator's own random streams, so `rng` is not used."""
        seed, self.seed = self.seed, None  # only the first reset is seeded
        return self._start(seed)

    def start(self, case, index):
        """The mazes draw part of the start noise from NumPy's global generator, whatever the seed of
        `reset`. So it is seeded here, and then put back to where the training left it."""
        seed, state = self.config.evaluation.seed + index, np.random.get_state()
        np.random.seed(seed)
        observation = self._start(seed)
        np.random.set_state(state)
        return observation

    def _start(self, seed):
        observation, _ = self.env.reset(seed=seed)
        self.observation, self.success = observation.astype(np.float32), False
        return self.observation

    def step(self, skill):
        before, reward, length = self.observation, 0.0, 0
        rl = self.config.rl
        for action in self.skills[skill].astype(np.float32):
            observation, value, terminated, truncated, info = self.env.step(action)
            reward += float(value) * (rl.discount ** length if rl.discount_per == "step" else 1)
            length += 1
            self.success = bool(info["success"])
            if terminated or truncated:
                break
        self.observation = observation.astype(np.float32)
        discount = 0.0 if terminated else discount_of(rl, length)
        return Step(Transition(before, skill, reward, self.observation, discount),
                    bool(terminated or truncated), length)

    def hindsight(self, rng):
        return ()

    def progress(self):
        return {}

    def score(self, rates):
        return rates["task"]
