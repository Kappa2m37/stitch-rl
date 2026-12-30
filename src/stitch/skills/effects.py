"""What a candidate does in the demonstrations, averaged over its occurrences."""
import numpy as np

from ..geometry import to_heading


def draw(rows, limit, rng):
    """At most `limit` of the rows, without replacement; None keeps all."""
    return rows if limit is None or len(rows) <= limit else rng.choice(rows, limit, replace=False)


def mobility(demos, candidates, limits, seed):
    """[n] mean displacement of the tracked object that moves farthest."""
    distances = []
    for name, position in demos.objects.items():
        rng = np.random.default_rng(seed)
        distances.append([
            np.linalg.norm(position[rows + len(word)] - position[rows], axis=1).mean()
            for word, rows in _sampled(candidates, limits[name], rng)
        ])
    return np.max(distances, 0)


def mean_effect(demos, candidates, names, limit, seed, turn=False):
    """[n, f] mean displacement of the named objects, seen from the heading at the start.

    turn=True adds the mean change of heading as the last column.
    """
    rng = np.random.default_rng(seed)
    result = []
    for word, rows in _sampled(candidates, limit, rng):
        ends, features = rows + len(word), []
        for name in names:
            move = demos.objects[name][ends] - demos.objects[name][rows]
            if demos.yaw is not None:
                move = to_heading(move, demos.yaw[rows])
            features.append(move.mean(0))
        if turn and demos.yaw is not None:
            change = demos.yaw[ends] - demos.yaw[rows]
            features.append([((change + np.pi) % (2 * np.pi) - np.pi).mean()])
        result.append(np.concatenate(features))
    return np.array(result, np.float64)


def fallen_share(demos, candidates):
    """[n] share of the occurrences that start while the agent is upside down."""
    return np.array([demos.fallen[rows].mean() for rows in candidates.starts])


def _sampled(candidates, limit, rng):
    for word, rows in zip(candidates.words, candidates.starts):
        yield word, draw(rows, limit, rng)
