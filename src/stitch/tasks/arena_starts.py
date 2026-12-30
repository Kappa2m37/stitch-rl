"""Start states of the Arena curriculum.

The near levels put ant, ball and goal at random places close to each other; the official levels use
the starts of the official tasks with the goal moved towards the ball. Starts in which the ball
rolls to the goal by itself are thrown away.
"""
import dataclasses
import json
import os
from pathlib import Path

import numpy as np


def load_starts(task, limits, simulator):
    """(qpos, qvel, goal), each [level, index, ...]. Built on first use, then read from `starts_file`."""
    path = Path(task.starts_file)
    keys = ("task_ids", "episode_steps", "goal_radius", "starts_seed", "starts_per_level",
            "starts_attempts", "starts_range", "near_levels", "official_levels")
    settings = json.dumps({key: dataclasses.asdict(task)[key] for key in keys})
    if not path.exists():
        print(f"Building the start states of the curriculum -> {path}", flush=True)
        qpos, qvel, goal = build_starts(task, limits, simulator)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.stem}.{os.getpid()}.npz")
        np.savez_compressed(temporary, qpos=qpos, qvel=qvel, goal=goal, settings=settings)
        os.replace(temporary, path)
    with np.load(path) as data:
        if str(data["settings"]) != settings:
            raise ValueError(f"{path} was built with other settings; choose another task.starts_file")
        return data["qpos"], data["qvel"], data["goal"]


def build_starts(task, limits, simulator):
    rng = np.random.default_rng(task.starts_seed)
    levels = [*task.near_levels, *task.official_levels]
    starts = []
    for number, (level, limit) in enumerate(zip(levels, limits)):
        accepted = []
        for attempt in range(task.starts_attempts):
            simulator.reset(task.task_ids[len(accepted) % len(task.task_ids)],
                            task.starts_seed + 100_000 * number + attempt)
            make = _near_start if number < len(task.near_levels) else _official_start
            start = make(level, task, simulator, rng)
            if not _solves_itself(start, limit, task, simulator):
                accepted.append(start)
            if len(accepted) == task.starts_per_level:
                break
        else:
            raise RuntimeError(f"Level {number + 1}: too few start states, raise task.starts_attempts")
        starts.append(accepted)
    return tuple(np.array([[start[part] for start in level] for level in starts]) for part in range(3))


def _near_start(level, task, simulator, rng):
    """Ant, ball and goal roughly on a line, at the distances and angles of the level."""
    qpos, qvel = simulator.qpos, simulator.qvel
    low, high = task.starts_range
    for _ in range(task.starts_attempts):
        towards_goal = rng.uniform(-np.pi, np.pi)
        ball = rng.uniform(low, high, size=2)
        goal = ball + rng.uniform(*level.ball_goal) * _unit(towards_goal)
        towards_ball = towards_goal + np.deg2rad(rng.uniform(-level.angle, level.angle))
        ant = ball - rng.uniform(*level.ant_ball) * _unit(towards_ball)
        if min(*goal, *ant) >= low and max(*goal, *ant) <= high:
            yaw = towards_ball + np.deg2rad(rng.uniform(-level.heading, level.heading))
            qpos[:2], qpos[15:17] = ant, ball
            qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            return qpos, np.zeros_like(qvel), goal
    raise RuntimeError("No start state fits into the arena")


def _official_start(level, task, simulator, rng):
    """The start of an official task with a goal on the way from the ball to the official goal."""
    qpos, qvel = simulator.qpos, simulator.qvel
    ball, way = qpos[15:17], simulator.goal - qpos[15:17]
    if level.goal_fraction is not None:
        return qpos, qvel, ball + level.goal_fraction * way
    length = np.linalg.norm(way)
    return qpos, qvel, ball + min(rng.uniform(*level.goal_distance), length) * way / length


def _solves_itself(start, limit, task, simulator):
    """Does the ball reach the goal within `limit` steps while the ant does nothing?"""
    qpos, _, goal = start
    if np.linalg.norm(qpos[15:17] - goal) <= task.goal_radius:
        return True
    simulator.restore(*start)
    for _ in range(limit):
        simulator.step(np.zeros(8))
        if np.linalg.norm(simulator.qpos[15:17] - goal) <= task.goal_radius:
            return True
    return False


def _unit(angle):
    return np.array([np.cos(angle), np.sin(angle)])
