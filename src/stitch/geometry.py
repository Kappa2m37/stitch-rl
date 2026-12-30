"""Rotations shared by the demonstrations and the tasks. Quaternions are MuJoCo's (w, x, y, z)."""
import numpy as np


def yaw_of(quaternion):
    """Heading around the vertical axis, for one quaternion or an [N, 4] array."""
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def up_of(quaternion):
    """Height of the body's up axis: 1 = upright, 0 = on its side, -1 = upside down."""
    _, x, y, _ = np.moveaxis(quaternion, -1, 0)
    return 1 - 2 * (x * x + y * y)


def to_heading(xy, yaw):
    """Rotate world x-y vectors into the frame that faces along the heading."""
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([c * x + s * y, -s * x + c * y], -1)


def rotate(quaternion, vector):
    """Rotate a vector from the frame of the body into the world."""
    w, axis = quaternion[0], quaternion[1:]
    return (2 * np.dot(axis, vector) * axis + (w * w - np.dot(axis, axis)) * vector
            + 2 * w * np.cross(axis, vector))
