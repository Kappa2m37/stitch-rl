"""Step 5, scored candidates -> library."""
import numpy as np
from sklearn.cluster import KMeans

from . import effects

RESAMPLED_STEPS = 16  # skills of different lengths are compared at this many moments


def find_eligible(demos, candidates, config):
    """Apply the two rules of section `eligibility`.

    Returns (moving, eligible): candidates that move enough, and those of them that may be selected.
    """
    c = config.eligibility
    move = effects.mobility(demos, candidates, c.mobility_samples, config.candidates.sample_seed)
    moving = np.ones(len(move), bool)
    if c.mobility_percentile is not None:
        moving &= move >= np.percentile(move, c.mobility_percentile)
    if c.mobility_top is not None:
        farthest = np.argsort(-move)[:c.mobility_top]
        moving &= np.isin(np.arange(len(move)), farthest)
    eligible = moving.copy()
    if c.max_fallen is not None:
        eligible &= effects.fallen_share(demos, candidates) <= c.max_fallen
    return moving, eligible


def behavior_groups(demos, candidates, moving, config):
    """[n] group of every moving candidate, by k-means on its mean effect; -1 for the others."""
    c = config.selection
    features = effects.mean_effect(demos, candidates, list(demos.objects), c.group_samples,
                                   config.candidates.sample_seed, turn=True)[moving]
    features = (features - features.mean(0)) / (features.std(0) + 1e-9)
    groups = np.full(len(moving), -1)
    kmeans = KMeans(c.groups, n_init=c.group_n_init, random_state=c.group_seed)
    groups[moving] = kmeans.fit_predict(features)
    return groups


def similarity(demos, candidates, centers, config):
    """[n, n] in (0, 1]: alike in their actions or alike in how they move the agent, whichever is more."""
    actions = np.array([_resample(centers[list(word)]).ravel() for word in candidates.words])
    agent = list(demos.objects)[:1]
    effect = effects.mean_effect(demos, candidates, agent, config.candidates.samples,
                                 config.candidates.sample_seed)
    return np.maximum(_closeness(actions), _closeness(effect))


def select_grouped(score, groups, eligible, similar, config):
    """Best candidate of every group first; then fill up, preferring high scores and new behaviour."""
    size, weight = config.selection.library_size, config.selection.similarity_weight
    if eligible.sum() < size:
        raise ValueError(f"Only {eligible.sum()} eligible candidates for {size} skills")
    best = [max(np.flatnonzero(eligible & (groups == group)), key=lambda i: score[i])
            for group in np.unique(groups[eligible])]
    chosen = sorted(best, key=lambda i: -score[i])[:size]
    free = eligible.copy()
    free[chosen] = False
    while len(chosen) < size:
        value = np.where(free, score - weight * similar[:, chosen].max(1), -np.inf)
        chosen.append(np.argmax(value))
        free[chosen[-1]] = False
    return [int(i) for i in chosen]


def select_longest(candidates, config):
    """Baseline of Subwords as Skills: the longest candidates, the earliest merge first."""
    order = np.argsort(-candidates.lengths, kind="stable")
    return [int(i) for i in order[:config.selection.library_size]]


def select_most_frequent(candidates, config):
    """Baseline: the candidates with the most occurrences, the earliest merge first."""
    order = np.argsort(-candidates.counts, kind="stable")
    return [int(i) for i in order[:config.selection.library_size]]


def _resample(actions):
    """Stretch or squeeze a skill to a fixed number of moments."""
    moments = np.linspace(0, len(actions) - 1, RESAMPLED_STEPS)
    return np.stack([np.interp(moments, np.arange(len(actions)), joint) for joint in actions.T], 1)


def _closeness(features):
    """exp(-2 * distance / typical distance) for every pair of rows."""
    squares = (features ** 2).sum(1)
    distance = np.sqrt(np.maximum(squares[:, None] + squares - 2 * features @ features.T, 0))
    typical = np.median(distance[np.triu_indices(len(distance), 1)]) + 1e-9
    return np.exp(-2 * distance / typical)
