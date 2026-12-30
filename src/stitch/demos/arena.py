"""AntSoccer Arena demonstrations from the raw OGBench file (22 positions, 20 velocities per step)."""
import numpy as np

from ..geometry import to_heading, up_of, yaw_of
from .ant import ant_body
from .format import Episode, assemble


def load(config):
    with np.load(config.dataset) as raw:
        actions, qpos, qvel = raw["actions"], raw["qpos"], raw["qvel"]
        ends = np.flatnonzero(raw["terminals"])  # last row of an episode: final state, unused action
    episodes, start = [], 0
    for end in ends:
        episodes.append(_episode(actions[start:end], qpos[start:end + 1], qvel[start:end + 1]))
        start = end + 1
    return assemble(episodes, config)


def _episode(actions, qpos, qvel):
    yaw = yaw_of(qpos[:, 3:7])
    body = ant_body(qpos, qvel).astype(np.float32)
    ball, velocity = qpos[:, 15:18] - qpos[:, :3], qvel[:, 14:17]
    ball = np.c_[to_heading(ball[:, :2], yaw), ball[:, 2]]
    velocity = np.c_[to_heading(velocity[:, :2], yaw), velocity[:, 2]]
    precise = qpos.astype(np.float64)
    return Episode(
        actions=actions.astype(np.float32),
        simulator=np.c_[qpos, qvel],
        state=np.c_[body, ball, velocity].astype(np.float32),
        body=body,
        objects={"ant": precise[:, :2], "ball": precise[:, 15:17]},
        yaw=yaw_of(precise[:, 3:7]),
        fallen=up_of(precise[:, 3:7]) <= 0,
    )
