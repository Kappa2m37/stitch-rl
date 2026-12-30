"""AntMaze: walk to a goal cell. One policy serves all goals; training starts with the near ones."""
from typing import NamedTuple

import gymnasium as gym
import numpy as np

from .base import Step, Transition, discount_of, with_later_records
from .curriculum import Curriculum
from .maze import WALL, PathLength, cells_by_distance


class Record(NamedTuple):
    """A played skill: all that is needed to recompute its transition for another goal."""

    skill: int
    before: dict             # observations of the simulator
    after: dict
    positions: np.ndarray    # x-y after every environment step


class Task:
    def __init__(self, config, library, training):
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
        task, simulator = config.task, library.task_info["simulator"]
        # Episodes do not end at the goal: every step within the goal radius is worth 1.
        options = {**simulator["kwargs"], "continuing_task": True, "reset_target": False}
        self.env = gym.make(simulator["id"], max_episode_steps=simulator["max_episode_steps"],
                            **options)
        self.maze = self.env.unwrapped.maze
        self.config, self.skills = config, library.actions
        mean = np.array(library.task_info["observation_mean"], np.float32)
        std = np.array(library.task_info["observation_std"], np.float32)
        self.mean, self.std = np.r_[mean, mean[:2]], np.r_[std, std[:2]]  # goal: scaled like the ant
        self.observation_size = len(self.mean)

        self.start_cell = tuple(task.start_cell)
        self.cells = cells_by_distance(self.maze.maze_map, self.start_cell)
        self.goals = {f"distance_{distance}_cell_{row}_{column}": (distance, (row, column))
                      for distance, cells in self.cells.items() for row, column in cells
                      if [row, column] in task.goal_cells}
        if len(self.goals) != len(task.goal_cells):
            raise ValueError(f"task.goal_cells must be different cells that can be reached: {self.cells}")
        self.cases = list(self.goals)
        self.curriculum = Curriculum(task, 1, task.first_distance, max(self.cells))
        self.goal_rng = np.random.default_rng(config.rl.seed + 12345)
        self.seed = config.rl.seed
        self.path_length = PathLength(self.maze, task.shaping_walls) if training else None

    def reset(self, rng):
        """Training goals have a random stream of their own, so `rng` is not used."""
        self.distance = self.curriculum.draw(self.goal_rng)
        cells = self.cells[self.distance]
        seed, self.seed = self.seed, None  # only the first reset is seeded
        return self._start(cells[int(self.goal_rng.integers(len(cells)))], seed)

    def start(self, case, index):
        distance, cell = self.goals[case]
        return self._start(cell, self.config.evaluation.seed + 1000 * self.config.rl.seed
                           + 37 * distance + index)

    def _start(self, cell, seed):
        options = {"reset_cell": np.array(self.start_cell), "goal_cell": np.array(cell)}
        self.raw, _ = self.env.reset(seed=seed, options=options)
        self.goal, self.episode, self.success = self.raw["desired_goal"], [], False
        return self._observe(self.raw, self.goal)

    def step(self, skill):
        before, positions = self.raw, []
        for action in self.skills[skill]:
            self.raw, _, terminated, truncated, info = self.env.step(action)
            positions.append(self.raw["achieved_goal"])
            self.success = self.success or info["success"]
            if terminated or truncated:
                break
        self.episode.append(Record(skill, before, self.raw, np.array(positions)))
        done = terminated or truncated
        if done and self.path_length:
            self.curriculum.record(self.distance, self.success)
        return Step(self._transition(self.episode[-1], self.goal), done, len(positions))

    def hindsight(self, rng):
        """The place the ant reached at the end of a later skill becomes the goal."""
        for record, later in with_later_records(self.episode, self.config.rl.hindsight, rng):
            goal = later.positions[-1]
            row, column = self.maze.cell_xy_to_rowcol(goal)
            if self.maze.maze_map[row][column] != WALL:
                yield self._transition(record, goal)

    def _transition(self, record, goal):
        reward = float(self.env.unwrapped.compute_reward(record.positions, goal, {}).sum())
        discount = discount_of(self.config.rl, len(record.positions))
        if self.path_length:
            before, after = (self._potential(raw, goal) for raw in (record.before, record.after))
            reward += discount * after - before
        return Transition(self._observe(record.before, goal), record.skill, reward,
                          self._observe(record.after, goal), discount)

    def _potential(self, raw, goal):
        cell = tuple(self.maze.cell_xy_to_rowcol(goal))
        return -self.config.task.shaping_weight * self.path_length(raw["achieved_goal"], cell)

    def _observe(self, raw, goal):
        """Position (2), joints and velocities (27) and goal position (2), standardised."""
        vector = np.concatenate([raw["achieved_goal"], raw["observation"], goal])
        return np.clip((vector.astype(np.float32) - self.mean) / self.std, -10, 10)

    def progress(self):
        return {"largest_distance": self.curriculum.newest}

    def score(self, rates):
        """Mean over the goals that are far enough away (task.report_distance)."""
        return float(np.mean([rates[case] for case, (distance, _) in self.goals.items()
                              if distance >= self.config.task.report_distance]))
