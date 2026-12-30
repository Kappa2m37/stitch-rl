"""The skill library: a fixed set of open-loop action sequences, stored as one JSON file."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..config import LIBRARY_SECTIONS, Config
from . import bpe, candidates, length, scores, selection
from .tokenizer import Tokenizer


@dataclass
class Library:
    centers: np.ndarray         # [codes, action_dim] action that is executed for every token
    skills: list[dict]          # tokens and statistics of every skill, in the order of selection
    task_info: dict             # what the RL task needs from the data set (observation statistics, ...)
    config: dict                # the sections of the configuration that built the library
    summary: dict               # sizes of the intermediate steps
    provenance: dict = field(default_factory=dict)  # code version and time

    @property
    def actions(self):
        """One [steps, action_dim] array per skill."""
        return [self.centers[skill["tokens"]] for skill in self.skills]

    def save(self, path):
        data = dataclasses.asdict(self)
        data["centers"] = self.centers.tolist()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["centers"] = np.array(data["centers"], np.float64)
        return cls(**data)


@threadpool_limits.wrap(limits=1)  # k-means centres depend on the number of threads
def build_library(demos, config: Config) -> Library:
    """Demonstrations -> tokens -> candidates -> scores -> library."""
    tokenizer = Tokenizer(config.tokenizer).fit(demos.actions, demos.all_actions)
    stream = candidates.token_stream([tokenizer.encode(piece) for piece in demos.actions])
    lengths, measured = length.choose_lengths(demos, config.candidates)
    for wanted in lengths:
        vocabulary = bpe.learn_vocabulary(stream, config.tokenizer.codes, config.bpe.merges,
                                          wanted.max_length, config.bpe.min_count)
        pool = candidates.find_candidates(stream, vocabulary, wanted)
        if len(pool.words) >= config.selection.library_size:
            break
    moving, eligible = selection.find_eligible(demos, pool, config)
    score, terms = scores.score_candidates(demos, pool, eligible, config, config.tokenizer.seed)
    groups = selection.behavior_groups(demos, pool, moving, config)
    if config.selection.rule == "longest":
        chosen = selection.select_longest(pool, config)
    elif config.selection.rule == "most_frequent":
        chosen = selection.select_most_frequent(pool, config)
    else:
        similar = selection.similarity(demos, pool, tokenizer.centers, config)
        chosen = selection.select_grouped(score, groups, eligible, similar, config)
    skills = [{"tokens": [int(token) for token in pool.words[i]], "group": int(groups[i]),
               "score": float(score[i]), **{name: float(term[i]) for name, term in terms.items()}}
              for i in chosen]
    settings = dataclasses.asdict(config)
    summary = {"lengths": [wanted.min_length, wanted.max_length], **measured,
               "pieces": len(demos.actions), "tokens": int((stream >= 0).sum()),
               "vocabulary": len(vocabulary), "candidates": len(pool.words),
               "moving": int(moving.sum()), "eligible": int(eligible.sum())}
    return Library(np.array(tokenizer.centers, np.float64), skills, demos.task_info,
                   {name: settings[name] for name in LIBRARY_SECTIONS}, summary)
