"""AntSoccer Arena: push the ball to a goal. Training mixes the official tasks with easier starts.

Simulator state of OGBench: qpos = ant position (0-2) and orientation (3-6), leg joints (7-14), ball
position (15-17) and orientation (18-21); qvel = the matching velocities: ant (0-5), leg joints
(6-13), ball (14-16) and its rotation (17-19).
"""
from typing import NamedTuple

import numpy as np

from ..geometry import rotate, to_heading, up_of, yaw_of
from .arena_starts import load_starts
from .base import Step, Transition, discount_of, with_later_records
from .curriculum import Curriculum

ANT, BALL = slice(0, 2), slice(15, 17)


class Simulator:
    """The OGBench environment with resets that only depend on their arguments."""

    def __init__(self):
        import mujoco
        import ogbench

        self.mujoco = mujoco
        self.env = ogbench.make_env_and_datasets("antsoccer-arena-navigate-v0", env_only=True,
                                                 terminate_at_goal=False)
        self.raw = self.env.unwrapped
        self.reset(1, 0)

    def reset(self, task_id, seed):
        """Start one of the official tasks."""
        np.random.seed(seed)              # OGBench draws the start noise from the global generator ...
        self.env.action_space.seed(seed)  # ... and lets the ant land with a few random actions
        self.env.reset(seed=seed, options={"task_id": task_id})

    def restore(self, qpos, qvel, goal):
        """Continue from a given state with a given goal."""
        self.mujoco.mj_resetData(self.raw.model, self.raw.data)
        self.raw.set_state(qpos, qvel)
        self.raw.data.qacc_warmstart[:] = 0
        self.raw.set_goal(goal_xy=goal)
        self.mujoco.mj_forward(self.raw.model, self.raw.data)

    def step(self, action):
        self.env.step(action)

    @property
    def qpos(self):
        return self.raw.data.qpos.copy()

    @property
    def qvel(self):
        return self.raw.data.qvel.copy()

    @property
    def goal(self):
        return np.array(self.raw.cur_goal_xy, np.float64)


class Record(NamedTuple):
    """A played skill: all that is needed to recompute its transition for another goal."""

    skill: int
    qpos: np.ndarray         # before the skill
    qvel: np.ndarray
    remaining: int           # environment steps the episode had left before the skill
    path: np.ndarray         # qpos after every environment step
    speeds: np.ndarray       # qvel after every environment step


def approach(qpos, goal, task):
    """The point behind the ball, seen from the goal, and whether the ant has reached it."""
    direction = goal - qpos[BALL]
    direction = direction / max(np.linalg.norm(direction), 1e-9)
    behind = np.clip(qpos[BALL] - task.behind_gap * direction, *task.behind_range)
    return behind, np.linalg.norm(qpos[ANT] - behind) <= task.push_radius, direction


def observe(qpos, qvel, goal, remaining, task):
    """45 numbers; directions are given relative to the heading of the ant."""
    ant, ball, yaw = qpos[ANT], qpos[BALL], yaw_of(qpos[3:7])
    behind, pushing, direction = approach(qpos, goal, task)
    # First walk to the point behind the ball, then push the ball towards the goal.
    target = task.push_lookahead * direction if pushing else behind - ant
    w, x, y, z = qpos[3:7]
    tilt = np.array([2 * (x * z + w * y), 2 * (y * z - w * x)])
    spin = rotate(qpos[18:22], qvel[17:20])
    speed, position = task.velocity_scale, task.position_scale
    return np.concatenate([
        qpos[2:3], to_heading(tilt, yaw), [up_of(qpos[3:7])], qpos[7:15],
        to_heading(qvel[:2], yaw) / speed, qvel[2:14] / speed,
        to_heading(ball - ant, yaw) / position, qpos[17:18],
        to_heading(qvel[14:16], yaw) / speed, qvel[16:17] / speed,
        to_heading(spin[:2], yaw) / speed, spin[2:] / speed,
        to_heading(target, yaw) / position, [pushing],
        (np.r_[ant, ball] - task.arena_center) / task.arena_scale,
        to_heading(goal - ball, yaw) / position,
        [np.clip(remaining / task.episode_steps, 0, 1)],
    ]).astype(np.float32)


def potential(qpos, goal, task):
    """Higher when the ball is closer to the goal and the ant closer to the point behind the ball."""
    behind, _, _ = approach(qpos, goal, task)
    return -(task.ball_weight * np.linalg.norm(qpos[BALL] - goal)
             + task.approach_weight * np.linalg.norm(qpos[ANT] - behind))


def transition(record, goal, config):
    """The transition of a played skill if the episode had had this goal; it ends at the first hit."""
    task, rl = config.task, config.rl
    hits = np.flatnonzero(np.linalg.norm(record.path[:, BALL] - goal, axis=1) <= task.goal_radius)
    length = int(hits[0]) + 1 if len(hits) else len(record.path)
    remaining = record.remaining - length
    ended = len(hits) > 0 or remaining <= 0
    qpos, qvel = record.path[length - 1], record.speeds[length - 1]
    reward = 0.0
    if len(hits):
        reward = task.goal_reward * (rl.discount ** (length - 1) if rl.discount_per == "step" else 1)
    discount = 0.0 if ended else discount_of(rl, length)
    after = potential(qpos, goal, task) if not ended else 0.0
    reward = reward + discount * after - potential(record.qpos, goal, task)
    return Transition(observe(record.qpos, record.qvel, goal, record.remaining, task), record.skill,
                      float(reward), observe(qpos, qvel, goal, remaining, task), discount)


class Task:
    observation_size = 45

    def __init__(self, config, library, training):
        task = config.task
        self.config, self.skills, self.simulator = config, library.actions, Simulator()
        self.cases = {f"task_{number}": number for number in task.task_ids}
        self.limits = ([level.steps for level in task.near_levels]
                       + [task.episode_steps] * len(task.official_levels))
        self.curriculum = Curriculum(task, 0, 0, len(self.limits) - 1)
        self.starts = load_starts(task, self.limits, self.simulator) if training else None
        self.episodes = self.steps = self.official_steps = 0

    def reset(self, rng):
        """An official task as long as their share of the steps is too small, else a curriculum start."""
        task = self.config.task
        if self.official_steps < task.full_task_fraction * self.steps:
            self.level = None
            number = int(rng.choice(task.task_ids))
            seed = task.reset_seed + 1_000_000 * self.config.rl.seed + self.episodes
            self.simulator.reset(number, seed)
            return self._begin(task.episode_steps)
        self.level = self.curriculum.draw(rng)
        qpos, qvel, goal = (values[self.level] for values in self.starts)
        index = int(rng.integers(len(qpos)))
        self.simulator.restore(qpos[index], qvel[index], goal[index])
        return self._begin(self.limits[self.level])

    def start(self, case, index):
        self.level, number = None, self.cases[case]
        self.simulator.reset(number, self.config.evaluation.seed + 1000 * number + index)
        return self._begin(self.config.task.episode_steps)

    def _begin(self, limit):
        self.goal, self.remaining = self.simulator.goal, limit
        self.episode, self.success = [], False
        return observe(self.simulator.qpos, self.simulator.qvel, self.goal, limit, self.config.task)

    def step(self, skill):
        simulator, path, speeds = self.simulator, [], []
        qpos, qvel, remaining = simulator.qpos, simulator.qvel, self.remaining
        for action in self.skills[skill][:remaining]:
            simulator.step(action)
            path.append(simulator.qpos)
            speeds.append(simulator.qvel)
            distance = np.linalg.norm(path[-1][BALL] - self.goal)
            if distance <= self.config.task.goal_radius:
                self.success = True
                break
        record = Record(skill, qpos, qvel, remaining, np.array(path), np.array(speeds))
        self.episode.append(record)
        self.remaining -= len(path)
        self.steps += len(path)
        self.official_steps += len(path) if self.level is None else 0
        done = self.success or self.remaining <= 0
        if done:
            self.episodes += 1
            self.curriculum.record(self.level, self.success)
        return Step(transition(record, self.goal, self.config), done, len(path))

    def hindsight(self, rng):
        """The place the ball reached at the end of a later skill becomes the goal."""
        for record, later in with_later_records(self.episode, self.config.rl.hindsight, rng):
            goal = later.path[-1, BALL]
            if np.linalg.norm(record.qpos[BALL] - goal) > self.config.task.goal_radius:
                yield transition(record, goal, self.config)

    def progress(self):
        return {"level": self.curriculum.newest + 1, "levels": len(self.limits)}

    def score(self, rates):
        return float(np.mean(list(rates.values())))
