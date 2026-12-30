"""Read an experiment configuration.

Every adjustable value is written out in configs/*.yaml, where the comments say what it does. A file
can start from another one (`extends: name`) and then only lists what is different. The classes below
only fix the names and types: a misspelled, unknown or missing key is an error, never a silent default.
"""
from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).parent / "configs"

# Sections that are used up when the library is built; the others belong to the training of the policy.
LIBRARY_SECTIONS = (
    "env", "demos", "tokenizer", "bpe", "candidates", "eligibility", "score", "selection")

# One change each to the full method, for scripts/stitch.py --ablation NAME.
ABLATIONS = {
    "no_gate": ["eligibility.mobility_percentile=null", "eligibility.mobility_top=null"],
    "no_handoff": ["score.weight_d=0", "score.weight_c=0"],
    "no_dispersion": ["score.weight_d=0"],
    "no_coverage": ["score.weight_c=0"],
    "no_frequency": ["score.weight_f=0"],
    "no_classes": ["selection.groups=1"],
    "no_diversity": ["selection.similarity_weight=0"],
    "raw_tokens": ["tokenizer.transform=whiten", "tokenizer.whiten_strength=0"],
    "full_whitening": ["tokenizer.transform=whiten", "tokenizer.whiten_strength=1"],
}
ABLATIONS["no_gate_no_handoff"] = ABLATIONS["no_gate"] + ABLATIONS["no_handoff"]


@dataclass
class DemosConfig:
    dataset: str
    min_change: float | None
    min_segment: int


@dataclass
class TokenizerConfig:
    seed: int
    codes: int
    transform: typing.Literal["raw", "smooth", "whiten"]
    smooth_window: int
    whiten_strength: float
    whiten_shrinkage: float
    decode: typing.Literal["center", "mean"]
    fit_on: typing.Literal["all", "kept"]
    fit_samples: int
    n_init: int
    max_iter: int


@dataclass
class BpeConfig:
    merges: int
    min_count: int


@dataclass
class CandidatesConfig:
    length_rule: typing.Literal["fixed", "auto"]
    min_length: int
    max_length: int
    min_occurrences: int
    max_count: int
    samples: int
    sample_seed: int


@dataclass
class EligibilityConfig:
    mobility_percentile: float | None
    mobility_top: int | None
    mobility_samples: dict[str, int | None]
    max_fallen: float | None


@dataclass
class ScoreConfig:
    name: typing.Literal["handoff", "ach", "achg", "frequency", "random"]
    weight_f: float
    weight_d: float
    weight_c: float
    weight_s: float
    reference_points: int
    neighbors: int
    start_draw: typing.Literal["own", "shared"]
    shuffle: typing.Literal["all", "eligible"]
    shuffle_draw: int


@dataclass
class SelectionConfig:
    rule: typing.Literal["grouped", "longest", "most_frequent"]
    library_size: int
    groups: int
    group_samples: int | None
    group_n_init: int
    group_seed: int
    similarity_weight: float


@dataclass
class RLConfig:
    seed: int
    device: str
    steps: int
    discount: float
    discount_per: typing.Literal["skill", "step"]
    hidden: int
    layers: int
    activation: typing.Literal["leaky_relu", "relu"]
    learning_rate: float
    target_rate: float
    grad_clip: float
    target_clip: float | None
    target_entropy: float
    alpha_init: float
    alpha_min: float
    alpha_max: float | None
    batch: int
    buffer: int
    update_every: int | None
    warmup: int
    warmup_unit: typing.Literal["steps", "transitions"]
    hindsight: int
    hindsight_first: bool
    log_every: int


@dataclass
class EvaluationConfig:
    every: int
    episodes: int
    final_episodes: int
    final_evaluations: int
    seed: int
    keep_checkpoints: int


@dataclass
class AntMazeTaskConfig:
    start_cell: list[int]
    goal_cells: list[list[int]]
    report_distance: int
    first_distance: int
    frontier_probability: float
    frontier_window: int
    frontier_trials: int
    frontier_success: float
    shaping_weight: float
    shaping_walls: bool


@dataclass
class NearLevelConfig:
    ball_goal: list[float]
    ant_ball: list[float]
    angle: float
    heading: float
    steps: int


@dataclass
class OfficialLevelConfig:
    goal_distance: list[float] | None
    goal_fraction: float | None


@dataclass
class ArenaTaskConfig:
    task_ids: list[int]
    episode_steps: int
    reset_seed: int
    goal_radius: float
    goal_reward: float
    ball_weight: float
    approach_weight: float
    behind_gap: float
    push_radius: float
    push_lookahead: float
    behind_range: list[float]
    position_scale: float
    velocity_scale: float
    arena_center: float
    arena_scale: float
    full_task_fraction: float
    frontier_probability: float
    frontier_window: int
    frontier_trials: int
    frontier_success: float
    starts_file: str
    starts_seed: int
    starts_per_level: int
    starts_attempts: int
    starts_range: list[float]
    near_levels: list[NearLevelConfig]
    official_levels: list[OfficialLevelConfig]


@dataclass
class KitchenTaskConfig:
    subtasks: list[str]
    episode_steps: int
    robot_noise: float
    object_noise: float
    shaping_weight: float
    hand_weight: float


@dataclass
class OGBenchTaskConfig:
    task_id: int


TASK_CONFIGS = {
    "antmaze": AntMazeTaskConfig,
    "arena": ArenaTaskConfig,
    "kitchen": KitchenTaskConfig,
    "ogbench": OGBenchTaskConfig,
}


@dataclass
class Config:
    env: str
    demos: DemosConfig
    tokenizer: TokenizerConfig
    bpe: BpeConfig
    candidates: CandidatesConfig
    eligibility: EligibilityConfig
    score: ScoreConfig
    selection: SelectionConfig
    rl: RLConfig
    evaluation: EvaluationConfig
    task: AntMazeTaskConfig | ArenaTaskConfig | KitchenTaskConfig | OGBenchTaskConfig


def load_config(name: str | Path, overrides: typing.Sequence[str] = ()) -> Config:
    """Read a YAML file (a path, or the name of a file in configs/) and apply `a.b=value` overrides."""
    path = Path(name)
    if not path.suffix:
        path = CONFIG_DIR / f"{name}.yaml"
    data = _read_yaml(path)
    for item in overrides:
        dotted, separator, value = item.partition("=")
        *parents, key = dotted.split(".")
        section = data
        for parent in parents:
            section = section.get(parent) if isinstance(section, dict) else None
        if not separator or not isinstance(section, dict) or key not in section:
            raise ValueError(f"Expected section.key=value with a key of {path.name}, got: {item}")
        section[key] = yaml.safe_load(value)
    return parse_config(data)


def _read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" not in data:
        return data
    base = _read_yaml(path.parent / f"{data.pop('extends')}.yaml")
    for section, values in data.items():
        if isinstance(values, dict) and isinstance(base.get(section), dict):
            unknown = sorted(set(values) - set(base[section]))
            if unknown:
                raise ValueError(f"{path.name}: unknown keys {unknown} in section {section}")
            base[section].update(values)
        else:
            base[section] = values
    return base


def parse_config(data: dict) -> Config:
    """Turn the nested dictionary of a YAML file into a checked Config."""
    if not isinstance(data, dict) or data.get("env") not in TASK_CONFIGS:
        raise ValueError(f"env must be one of {sorted(TASK_CONFIGS)}")
    hints = {**typing.get_type_hints(Config), "task": TASK_CONFIGS[data["env"]]}
    return _read(Config, data, "", hints)


def save_config(config: Config, path: str | Path) -> None:
    text = yaml.safe_dump(dataclasses.asdict(config), sort_keys=False)
    Path(path).write_text(text, encoding="utf-8")


def _read(cls, data, where, hints=None):
    if not isinstance(data, dict):
        raise TypeError(f"{where or 'The configuration'} must be a mapping")
    hints = hints or typing.get_type_hints(cls)
    unknown, missing = sorted(set(data) - set(hints)), sorted(set(hints) - set(data))
    if unknown or missing:
        raise ValueError(f"{where or 'Top level'}: unknown keys {unknown}, missing keys {missing}")
    return cls(**{key: _check(data[key], hint, f"{where}.{key}".lstrip("."))
                  for key, hint in hints.items()})


def _check(value, hint, where):
    """Return the value if it matches the type hint (whole numbers are accepted for float)."""
    if dataclasses.is_dataclass(hint):
        return _read(hint, value, where)
    origin, arguments = typing.get_origin(hint), typing.get_args(hint)
    if origin is typing.Literal:
        if value in arguments:
            return value
    elif origin is types.UnionType:
        if value is None:
            return None
        return _check(value, arguments[0], where)
    elif origin is list:
        if isinstance(value, list):
            return [_check(item, arguments[0], f"{where}[{i}]") for i, item in enumerate(value)]
    elif origin is dict:
        if isinstance(value, dict):
            return {key: _check(item, arguments[1], f"{where}.{key}") for key, item in value.items()}
    elif hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    elif isinstance(value, hint) and (hint is bool or not isinstance(value, bool)):
        return value
    expected = arguments if origin is typing.Literal else getattr(hint, "__name__", hint)
    raise ValueError(f"{where}: expected {expected}, got {value!r}")
