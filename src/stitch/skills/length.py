"""How long may a skill be? Measured on the demonstrations alone (candidates.length_rule: auto).

A skill is played without looking at the state again, so long skills only pay off if the
demonstrated actions can be predicted that way. Two votes, and both are needed:

    A  the last action predicts the next one almost as well as the new state does (ratio >= 0.85),
       and actions stay correlated for at least 5 steps;
    B  the state and action at the start still predict actions more than 10 steps ahead with 80 % of
       the accuracy that the current state would give.

Then skills have 13 to 15 steps, otherwise candidates.min_length to max_length: a wrong "long" costs
more than a missed one.
"""
import dataclasses

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

LONG = 13, 15
SAMPLES, NEIGHBORS, FARTHEST = 60_000, 10, 30


def choose_lengths(demos, config):
    """Return (list of `candidates` settings to try in this order, measurements)."""
    if config.length_rule == "fixed":
        return [config], {}
    if demos.logged is None:
        raise ValueError("candidates.length_rule: auto needs the logged observations, which the "
                         "demonstrations of this environment do not provide; use fixed")
    states = _standardized([observations for observations, _ in demos.logged])
    actions = _standardized([actions for _, actions in demos.logged])
    measured = {"open_loop_ratio": open_loop_ratio(states, actions),
                "correlation_time": correlation_time(actions)}
    if measured["open_loop_ratio"] >= 0.85 and measured["correlation_time"] >= 5:
        measured["predictable_steps"] = predictable_steps(states, actions)
    if measured.get("predictable_steps", 0) <= 10:
        return [config], measured
    # Noisy actions may leave no long sequence that is repeated often enough: then the normal length.
    long = dataclasses.replace(config, min_length=LONG[0], max_length=LONG[1])
    return [long, config], measured


def open_loop_ratio(states, actions):
    """Accuracy of last action -> next action, divided by the accuracy of new state -> next action."""
    pairs = [(s, a) for s, a in zip(states, actions) if len(a) > 1]
    last = np.concatenate([a[:-1] for _, a in pairs])
    following = np.concatenate([a[1:] for _, a in pairs])
    state = np.concatenate([s[1:] for s, _ in pairs])
    fit, test = _split(len(following))
    return (_r2(last[fit], following[fit], last[test], following[test])
            / _r2(state[fit], following[fit], state[test], following[test]))


def correlation_time(actions):
    """First lag at which the autocorrelation of the actions falls below 1/e."""
    for lag in range(1, FARTHEST + 1):
        if np.mean([(a[:-lag] * a[lag:]).mean() for a in actions if len(a) > lag]) < 1 / np.e:
            return lag
    return FARTHEST + 1


def predictable_steps(states, actions, ratio=0.8):
    """How far ahead the state and action at the start predict actions almost as well as the state there."""
    index = np.array([(e, t) for e, a in enumerate(actions) for t in range(len(a) - FARTHEST)])
    fit, test = (index[rows] for rows in _split(len(index)))

    def rows(episodes, where, ahead=0):
        return np.stack([episodes[e][t + ahead] for e, t in where])

    start = [np.c_[rows(states, where), rows(actions, where)] for where in (fit, test)]
    for ahead in range(1, FARTHEST + 1):
        wanted = [rows(actions, where, ahead) for where in (fit, test)]
        open_loop = _r2(start[0], wanted[0], start[1], wanted[1])
        closed_loop = _r2(rows(states, fit, ahead), wanted[0], rows(states, test, ahead), wanted[1])
        if open_loop / max(closed_loop, 1e-6) < ratio:
            return ahead - 1
    return FARTHEST


def _r2(fit_x, fit_y, test_x, test_y):
    predicted = KNeighborsRegressor(NEIGHBORS, n_jobs=-1).fit(fit_x, fit_y).predict(test_x)
    return float(1 - ((test_y - predicted) ** 2).sum() / ((test_y - test_y.mean(0)) ** 2).sum())


def _split(count):
    """Random rows for fitting (5/6) and testing (1/6)."""
    chosen = np.random.default_rng(0).choice(count, min(SAMPLES, count), replace=False)
    return np.split(chosen, [len(chosen) * 5 // 6])


def _standardized(episodes):
    episodes = [np.asarray(episode, np.float32) for episode in episodes]
    joined = np.concatenate(episodes)
    mean, std = joined.mean(0), joined.std(0) + 1e-6
    return [(episode - mean) / std for episode in episodes]
