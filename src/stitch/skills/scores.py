"""Step 4, candidates -> scores.

Every term is replaced by its normal rank score z(.) before the terms are added:

    handoff   = weight_f * z(log F) - weight_d * z(D) + weight_c * z(C)   agent and objects
    ach       = the same, with D and C of the agent only
    achg      = ach + weight_s * z(S)
    frequency = z(log F)
    random    = the values of handoff, dealt to the candidates at random

F  number of occurrences in the demonstrations
D  spread of the end states: how far apart the occurrences end
C  density of skill starts around the end states: does another skill usually start where this one ends
S  spread of the start states: from how many different states the skill was used
"""
import numpy as np
from scipy.special import gammaln
from scipy.stats import norm, rankdata
from sklearn.neighbors import NearestNeighbors

from .effects import draw


def score_candidates(demos, candidates, eligible, config, tokenizer_seed):
    """Return (score [n], {term: values [n]})."""
    c = config.score
    terms = {"F": candidates.counts}
    result = rank_score(np.log(terms["F"]))
    if c.name != "frequency":
        result = c.weight_f * result
        states = demos.body if c.name in ("ach", "achg") else demos.state
        terms.update(state_terms(states, candidates, config))
        result = (result - c.weight_d * rank_score(terms["D"]) + c.weight_c * rank_score(terms["C"]))
    if c.name == "achg":
        result = result + c.weight_s * rank_score(terms["S"])
    if c.name == "random":
        dealt = eligible if c.shuffle == "eligible" else np.ones(len(result), bool)
        rng = np.random.default_rng([tokenizer_seed, c.shuffle_draw])
        result[dealt] = rng.permutation(result[dealt])
    return result, terms


def rank_score(values):
    """Ranks mapped to the quantiles of a normal distribution; robust to heavy tails."""
    return norm.ppf(rankdata(values) / (len(values) + 1))


def state_terms(states, candidates, config):
    """D, C and S per state dimension, with every dimension scaled to unit variance.

    Each term is measured on at most `candidates.samples` random occurrences of a skill. S looks at
    the occurrences that were drawn for D (start_draw: shared) or at a draw of its own (own).
    """
    states = (states - states.mean(0)) / (states.std(0) + 1e-6)
    limit, seed = config.candidates.samples, config.candidates.sample_seed
    rng = np.random.default_rng(seed)
    references = draw(np.concatenate(candidates.starts), config.score.reference_points, rng)
    density = LogDensity(states[references], config.score.neighbors)
    drawn = [draw(rows, limit, rng) for rows in candidates.starts]
    ends = [states[rows + length] for rows, length in zip(drawn, candidates.lengths)]
    if config.score.start_draw == "own":
        rng = np.random.default_rng(seed)
        drawn = [draw(rows, limit, rng) for rows in candidates.starts]
    return {
        "D": np.array([spread(end) for end in ends]),
        "C": np.array([density(end).mean() / states.shape[1] for end in ends]),
        "S": np.array([spread(states[rows]) for rows in drawn]),
    }


def spread(states):
    """Variance, averaged over the dimensions."""
    return ((states - states.mean(0)) ** 2).sum(1).mean() / states.shape[1]


class LogDensity:
    """k-nearest-neighbour estimate: log p(x) = log(k / N) - log(volume of the ball that holds k points)."""

    def __init__(self, points, neighbors):
        size, dimension = points.shape
        self.dimension = dimension
        self.index = NearestNeighbors(n_neighbors=neighbors).fit(points)
        unit_ball = (dimension / 2) * np.log(np.pi) - gammaln(dimension / 2 + 1)
        self.constant = np.log(neighbors / size) - unit_ball

    def __call__(self, states):
        radius = np.maximum(self.index.kneighbors(states)[0][:, -1], 1e-6)
        return self.constant - self.dimension * np.log(radius)
