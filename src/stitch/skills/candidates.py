"""Step 3, vocabulary -> candidates: token sequences of the wanted length with all their occurrences."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bpe import SEPARATOR


@dataclass
class Candidates:
    """n candidate skills in merge order. Occurrences may overlap each other."""

    words: list[tuple[int, ...]]   # code sequence of every candidate
    starts: list[np.ndarray]       # rows of `Demos` at which it starts, increasing

    @property
    def lengths(self):
        return np.array([len(word) for word in self.words])

    @property
    def counts(self):
        return np.array([len(rows) for rows in self.starts], np.float64)


def token_stream(pieces):
    """Join the tokens of all pieces, with a separator after each piece."""
    return np.concatenate([np.r_[tokens, SEPARATOR] for tokens in pieces]).astype(np.int64)


def find_candidates(stream, vocabulary, config):
    words = [word for word in vocabulary if config.min_length <= len(word) <= config.max_length]
    words = list(dict.fromkeys(words))  # two merge orders can give the same sequence; keep the first
    windows = {length: _Windows(stream, length) for length in {len(word) for word in words}}
    result = Candidates([], [])
    for word in words:
        rows = windows[len(word)].find(word)
        if len(rows) >= config.min_occurrences:
            result.words.append(word)
            result.starts.append(rows)
        if len(result.words) == config.max_count:
            break
    return result


class _Windows:
    """Lookup of all windows of one length in the token stream, by hash and then token by token."""

    BASE = np.uint64(1_000_003)

    def __init__(self, stream, length):
        self.stream, self.length = stream, length
        views = np.lib.stride_tricks.sliding_window_view(stream, length)
        rows = np.flatnonzero((views != SEPARATOR).all(1))
        hashes = self._hash(views.T)[rows]
        order = np.argsort(hashes, kind="stable")
        self.rows, self.hashes = rows[order], hashes[order]

    def find(self, word):
        key = self._hash(np.array(word)[:, None])[0]
        first, last = np.searchsorted(self.hashes, key, "left"), np.searchsorted(self.hashes, key, "right")
        rows = self.rows[first:last]
        same = self.stream[rows[:, None] + np.arange(self.length)] == np.array(word)
        return rows[same.all(1)]

    def _hash(self, columns):
        """Polynomial hash, modulo 2^64, of the windows whose i-th tokens are columns[i]."""
        value = np.zeros(columns.shape[1], np.uint64)
        for column in columns:
            value = value * self.BASE + column.astype(np.uint64) + np.uint64(1)
        return value
