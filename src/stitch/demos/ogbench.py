"""OGBench demonstrations (point maze, cube, scene): the observations hold everything that is needed."""
import os
from pathlib import Path

import numpy as np

from .format import Episode, assemble

# Start of the name: number of observation columns; those of the agent itself; those that say where
# the agent and the objects are (no joint angles, gripper or velocities).
COLUMNS = {
    "pointmaze": (2, np.arange(2), np.arange(2)),
    "cube-single": (28, np.arange(19), np.r_[12:15, 19:28]),  # hand, cube
    "scene": (40, np.arange(19), np.r_[12:15, 19:31, 32:35, 36, 38]),  # hand, cube, buttons, drawer, window
}


def load(config):
    folder = Path(os.environ.get("OGBENCH_DATASETS_PATH", "~/.ogbench/data")).expanduser()
    size, agent, places = next(
        (columns for name, columns in COLUMNS.items() if config.dataset.startswith(name)), (0, 0, 0))
    if not size:
        raise ValueError(f"{config.dataset}: add its observation columns to COLUMNS in {__name__}")
    with np.load(folder / f"{config.dataset}.npz") as raw:
        observations, actions = (raw[key].astype(np.float64) for key in ("observations", "actions"))
        ends = np.flatnonzero(raw["terminals"])
    if observations.shape[1] != size:
        raise ValueError(f"{config.dataset}: {observations.shape[1]} observation columns, not {size}")
    scene = observations[:, places]
    moves = ((scene - scene.mean(0)) / (scene.std(0) + 1e-6)).astype(np.float32)
    episodes, start = [], 0
    for end in ends:
        rows = slice(start, end + 1)  # the last row is the final state; its action was never executed
        episodes.append(Episode(
            actions=actions[start:end],
            simulator=observations[rows],
            state=scene[rows].astype(np.float32),
            body=observations[rows][:, agent].astype(np.float32),
            objects={"scene": moves[rows]},
            logged=(observations[rows], actions[rows]),
        ))
        start = end + 1
    return assemble(episodes, config)
