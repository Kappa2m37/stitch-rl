"""What the training loop expects from a task.

A task wraps a simulator and plays whole skills. Everything that differs between the environments is
in here: observation, reward, shaping, goals for hindsight, curriculum and evaluation episodes. The
modules antmaze, arena, kitchen and ogbench each have a class Task(config, library, training) with

    observation_size        length of the observation vector
    skills                  list of [steps, action_dim] arrays
    success                 True once the running episode has reached its goal
    reset(rng)              start a training episode, return the observation
    step(skill)             play one skill to its end, return a Step
    hindsight(rng)          transitions of the finished episode, recomputed for other goals
    progress()              state of the curriculum, for the log
    cases                   names of the evaluation settings (goals or official tasks)
    start(case, index)      start evaluation episode number `index` of a case, return the observation
    score(rates)            {case: success rate} -> one number, the score of an evaluation
"""
from typing import NamedTuple

import numpy as np


class Transition(NamedTuple):
    observation: np.ndarray
    skill: int
    reward: float
    next_observation: np.ndarray
    discount: float          # weight of the value of next_observation; 0 if the episode ended there


class Step(NamedTuple):
    transition: Transition
    done: bool
    length: int              # environment steps the skill took


def discount_of(config, steps):
    """Discount of a skill that took `steps` environment steps (rl.discount, rl.discount_per)."""
    return config.discount if config.discount_per == "skill" else config.discount ** steps


def with_later_records(episode, copies, rng):
    """Pairs (record, random record from there to the end of the episode); each record comes `copies` times."""
    for first, record in enumerate(episode):
        for _ in range(copies):
            yield record, episode[int(rng.integers(first, len(episode)))]
