"""The ant body, shared by AntMaze and Arena."""
import numpy as np

from ..geometry import to_heading, yaw_of


def ant_body(qpos, qvel):
    """The 27 numbers that describe the ant itself, without its position and heading in the world:
    height, orientation (4), joint angles (8), velocity (3), angular velocity (3), joint speeds (8).

    The orientation keeps the sign it has in the data, although q and -q are the same pose.
    """
    w, x, y, z = qpos[:, 3:7].T
    yaw = yaw_of(qpos[:, 3:7])
    c, s = np.cos(yaw / 2), np.sin(yaw / 2)
    orientation = np.stack([c * w + s * z, c * x + s * y, c * y - s * x, c * z - s * w], 1)
    velocity = np.c_[to_heading(qvel[:, :2], yaw), qvel[:, 2]]
    return np.concatenate([qpos[:, 2:3], orientation, qpos[:, 7:15], velocity, qvel[:, 3:14]], 1)
