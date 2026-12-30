"""The common format of demonstrations. Everything after this package is independent of the environment."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Episode:
    """One demonstration with T actions. Row arrays have T + 1 rows; row t is the state before action t."""

    actions: np.ndarray              # [T, action_dim]
    simulator: np.ndarray            # complete simulator state; only used to see how much a step changes
    state: np.ndarray                # agent and objects, without global position (D and C of "handoff")
    body: np.ndarray                 # agent only (D, C and S of "ach" and "achg")
    objects: dict[str, np.ndarray]   # coordinates of everything whose displacement counts; agent first
    yaw: np.ndarray | None = None    # heading of the agent; None if it has none
    fallen: np.ndarray | None = None  # True where the agent is upside down; None if it cannot fall
    # (observations, actions) row by row as they are stored in the data set, for skills/length.py
    logged: tuple[np.ndarray, np.ndarray] | None = None


@dataclass
class Demos:
    """The kept pieces of all demonstrations, laid end to end.

    A piece with T actions takes T + 1 rows, so rows line up with the token stream, which has one
    separator per piece: a skill of length n that starts at row p ends at row p + n.
    """

    actions: list[np.ndarray]        # one array per piece
    all_actions: np.ndarray          # every action, before the filter
    logged: list[tuple[np.ndarray, np.ndarray]] | None  # `Episode.logged` of all demonstrations
    state: np.ndarray
    body: np.ndarray
    objects: dict[str, np.ndarray]
    yaw: np.ndarray | None
    fallen: np.ndarray | None
    task_info: dict = field(default_factory=dict)  # what the RL task needs from the data set


def assemble(episodes, config, task_info=None):
    """Cut the episodes into pieces (section `demos` of the configuration) and join the pieces."""
    logged = [episode.logged for episode in episodes]
    pieces = list(_pieces(episodes, config.min_change, config.min_segment))
    if not pieces:
        raise ValueError("No demonstration survived the filter")

    def rows(get):
        if get(pieces[0][0]) is None:
            return None
        return np.concatenate([get(episode)[first:last + 1] for episode, first, last in pieces])

    return Demos(
        actions=[episode.actions[first:last] for episode, first, last in pieces],
        all_actions=np.concatenate([e.logged[1] if e.logged else e.actions for e in episodes]),
        logged=None if None in logged else logged,
        state=rows(lambda e: e.state),
        body=rows(lambda e: e.body),
        objects={name: rows(lambda e, name=name: e.objects[name]) for name in episodes[0].objects},
        yaw=rows(lambda e: e.yaw),
        fallen=rows(lambda e: e.fallen),
        task_info=task_info or {},
    )


def _pieces(episodes, min_change, min_segment):
    """Yield (episode, first, last) for every run of at least min_segment steps that change enough."""
    changes = [np.linalg.norm(np.diff(e.simulator, axis=0), axis=1) for e in episodes]
    threshold = 0.0 if min_change is None else min_change * float(np.concatenate(changes).mean())
    for episode, change in zip(episodes, changes):
        edges = np.diff(np.r_[False, change >= threshold, False].astype(np.int8))
        for first, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if last - first >= min_segment:
                yield episode, first, last
