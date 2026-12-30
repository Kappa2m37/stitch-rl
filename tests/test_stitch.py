"""Tests of src/stitch on small artificial data. Only the last four need a simulator."""
import dataclasses
import importlib.util
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from stitch import build_library as build_command
from stitch import evaluate as evaluate_command
from stitch import train as train_command
from stitch.config import ABLATIONS, CONFIG_DIR, load_config, parse_config, save_config
from stitch.demos import ogbench as ogbench_demos
from stitch.demos.ant import ant_body
from stitch.demos.format import Episode, assemble
from stitch.geometry import to_heading, yaw_of
from stitch.rl import training
from stitch.rl.replay import Replay
from stitch.skills import length, scores
from stitch.skills.bpe import SEPARATOR, learn_vocabulary
from stitch.skills.candidates import Candidates, find_candidates, token_stream
from stitch.skills.library import Library, build_library
from stitch.skills.selection import select_grouped
from stitch.skills.tokenizer import Tokenizer
from stitch.tasks import arena
from stitch.tasks.base import Step, Transition, with_later_records
from stitch.tasks.curriculum import Curriculum
from stitch.tasks.maze import PathLength, cells_by_distance

SMALL = ["demos.min_change=null", "demos.min_segment=2", "tokenizer.codes=6",
         "candidates.min_length=2", "candidates.max_length=6", "candidates.min_occurrences=3",
         "score.reference_points=200", "score.neighbors=3", "selection.library_size=8",
         "selection.groups=4"]
CONFIGS = sorted(str(path.relative_to(CONFIG_DIR).with_suffix("")) for path in CONFIG_DIR.rglob("*.yaml"))


@pytest.fixture(scope="module")
def demos():
    """A point that repeats six movement patterns; its position is the sum of its actions."""
    rng = np.random.default_rng(0)
    patterns = rng.uniform(-1, 1, (6, 5, 2))
    episodes = []
    for _ in range(40):
        actions = np.concatenate([patterns[i] for i in rng.integers(6, size=8)])
        actions = (actions + rng.normal(0, 0.02, actions.shape)).astype(np.float32)
        position = np.r_[np.zeros((1, 2)), actions.cumsum(0)]
        body = rng.normal(size=(len(position), 3))
        episodes.append(Episode(
            actions=actions, simulator=position, state=np.c_[body, position], body=body,
            objects={"ant": position}, yaw=np.zeros(len(position)),
            fallen=rng.random(len(position)) < 0.1, logged=(body[:-1], actions)))
    return assemble(episodes, load_config("antmaze", SMALL).demos, {"some": "information"})


# ---------------------------------------------------------------------------------- configuration


@pytest.mark.parametrize("name", CONFIGS)
def test_config_round_trip(name, tmp_path):
    config = load_config(name, ["rl.seed=5", "score.name=random"])
    assert (config.rl.seed, config.score.name) == (5, "random")
    save_config(config, tmp_path / "config.yaml")
    assert load_config(tmp_path / "config.yaml") == config


@pytest.mark.parametrize("override", [
    "rl.sede=5", "nothing.seed=5", "rl.seed", "rl.seed=fast", "rl.steps=1.5", "rl.seed=null",
    "score.name=best", "task.goal_cells=[[1, x]]"])
def test_config_rejects_mistakes(override):
    with pytest.raises(ValueError):
        load_config("antmaze", [override])


def test_config_has_no_silent_defaults():
    data = dataclasses.asdict(load_config("kitchen"))
    del data["rl"]["batch"]
    with pytest.raises(ValueError, match="batch"):
        parse_config(data)


def test_config_can_start_from_another_one(tmp_path):
    base, medium, large = (load_config(name) for name in (
        "antmaze", "six_envs/antmaze_medium", "six_envs/antmaze_large"))
    assert medium.rl.discount == large.rl.discount == 0.995 and base.rl.discount == 0.99
    assert medium.task.goal_cells == base.task.goal_cells != large.task.goal_cells
    path = tmp_path / "mistake.yaml"
    path.write_text(f"extends: {CONFIG_DIR}/antmaze\nrl: {{sede: 1}}\n")
    with pytest.raises(ValueError, match="sede"):
        load_config(path)


@pytest.mark.parametrize("name", CONFIGS)
def test_every_ablation_is_a_valid_setting(name):
    configs = {ablation: load_config(name, overrides) for ablation, overrides in ABLATIONS.items()}
    assert configs["no_gate_no_handoff"].eligibility.mobility_percentile is None
    assert configs["no_gate_no_handoff"].score.weight_c == 0
    assert all(config != load_config(name) for config in configs.values())


# ----------------------------------------------------------------------------------- demos, skills


def test_filter_cuts_demonstrations_where_nothing_happens():
    moves = np.array([1, 1, 1, 0, 1, 1, 1, 1, 0, 1], np.float32)[:, None]
    position = np.r_[[[0.0]], moves.cumsum(0)]
    episode = Episode(moves, position, position, position, {"ant": position})
    result = assemble([episode], load_config("antmaze", ["demos.min_segment=3"]).demos)
    assert [len(piece) for piece in result.actions] == [3, 4]
    # A piece with T actions has T + 1 rows, from the state before the first to the one after the last.
    assert result.objects["ant"][:, 0].tolist() == [0, 1, 2, 3, 3, 4, 5, 6, 7]
    assert len(result.all_actions) == 10 and result.yaw is None


def test_ant_body_ignores_place_and_heading():
    rng = np.random.default_rng(0)
    qpos, qvel = rng.normal(size=(5, 15)), rng.normal(size=(5, 14))
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    bodies = ant_body(qpos, qvel), ant_body(*_turn(qpos, qvel, 1.2, free_joints=[0]))
    for body in bodies:
        body[:, 1:5] *= np.sign(body[:, 1:2])  # a quaternion and its negative are the same orientation
    np.testing.assert_allclose(*bodies, atol=1e-9)


@pytest.mark.parametrize("transform", ["raw", "smooth", "whiten"])
def test_tokenizer_recovers_clusters(transform):
    rng = np.random.default_rng(0)
    centers = np.array([[1, 0], [-1, 0], [0, 2]], np.float32)
    codes = np.repeat(rng.integers(3, size=60), 5)  # constant for five steps, so smoothing is harmless
    piece = centers[codes] + rng.normal(0, 0.01, (300, 2)).astype(np.float32)
    config = load_config("antmaze", ["tokenizer.codes=3", f"tokenizer.transform={transform}",
                                     "tokenizer.fit_on=kept"]).tokenizer
    tokenizer = Tokenizer(config).fit([piece], piece)
    middle = np.arange(300) % 5 == 2
    decoded = tokenizer.centers[tokenizer.encode(piece)]
    np.testing.assert_allclose(decoded[middle], centers[codes][middle], atol=0.5)


def test_token_can_be_played_as_the_mean_of_its_actions():
    actions = np.random.default_rng(0).normal(size=(500, 2)) * [1, 5]
    options = ["tokenizer.codes=4", "tokenizer.transform=whiten", "tokenizer.fit_samples=100"]
    center, mean = (Tokenizer(load_config("antmaze", [*options, f"tokenizer.decode={rule}"]).tokenizer)
                    .fit([actions], actions) for rule in ("center", "mean"))
    codes = mean.encode(actions)
    np.testing.assert_array_equal(codes, center.encode(actions))
    np.testing.assert_allclose(mean.centers, [actions[codes == code].mean(0) for code in range(4)])
    assert not np.allclose(mean.centers, center.centers)


def test_length_rule_needs_predictable_actions():
    rng = np.random.default_rng(0)
    time = np.arange(80) * 0.05 + rng.uniform(0, 6, 60)[:, None]
    smooth = np.stack([np.sin(time), np.cos(time)], -1)
    states = smooth + rng.normal(0, 0.01, smooth.shape)
    config = load_config("antmaze", ["candidates.length_rule=auto"]).candidates

    def lengths(actions):
        chosen, _ = length.choose_lengths(SimpleNamespace(logged=list(zip(states, actions))), config)
        return [(c.min_length, c.max_length) for c in chosen]

    assert lengths(smooth) == [(13, 15), (6, 10)]  # the second one if long sequences do not repeat
    assert lengths(rng.normal(size=smooth.shape)) == [(6, 10)]
    with pytest.raises(ValueError, match="fixed"):
        length.choose_lengths(SimpleNamespace(logged=None), config)


def test_ogbench_demonstrations(tmp_path, monkeypatch):
    monkeypatch.setenv("OGBENCH_DATASETS_PATH", str(tmp_path))
    rng = np.random.default_rng(0)
    observations, actions = rng.normal(size=(20, 28)), rng.normal(size=(20, 5))
    terminals = np.isin(np.arange(20), [9, 19])
    np.savez(tmp_path / "cube-single-play-v0.npz", observations=observations, actions=actions,
             terminals=terminals)
    result = ogbench_demos.load(load_config("six_envs/cube").demos)
    assert [len(piece) for piece in result.actions] == [9, 9]  # the last row has no executed action
    np.testing.assert_allclose(result.actions[1], actions[10:19])
    assert result.state.shape == (20, 12) and result.body.shape == (20, 19)
    assert len(result.all_actions) == 20 and len(result.logged) == 2


def test_bpe_matches_counting_everything_again():
    rng = np.random.default_rng(0)
    for codes in (2, 3, 8):
        stream = rng.integers(codes, size=300)
        stream[rng.random(300) < 0.05] = SEPARATOR
        found = learn_vocabulary(stream, codes, merges=40, max_length=6, min_count=3)
        assert found == _simple_bpe(stream, codes, merges=40, max_length=6, min_count=3)
        assert len(found) > codes


def _simple_bpe(stream, codes, merges, max_length, min_count):
    tokens, words = stream.tolist(), [(code,) for code in range(codes)]
    for _ in range(merges):
        counts = Counter(
            (a, b) for a, b in pairwise(tokens)
            if SEPARATOR not in (a, b) and len(words[a]) + len(words[b]) <= max_length)
        pair = min(counts, key=lambda pair: (-counts[pair], pair), default=None)
        if pair is None or counts[pair] < min_count:
            break
        merged, i = [], 0
        while i < len(tokens):
            both = tuple(tokens[i:i + 2]) == pair
            merged.append(len(words) if both else tokens[i])
            i += 2 if both else 1
        tokens, words = merged, [*words, words[pair[0]] + words[pair[1]]]
    return words


def test_candidates_find_every_occurrence_within_a_piece():
    config = load_config("antmaze", ["candidates.min_length=2", "candidates.max_length=3",
                                     "candidates.min_occurrences=2"]).candidates
    stream = token_stream([np.array([0, 1, 0, 1, 0]), np.array([1, 0, 1, 1])])
    vocabulary = [(0,), (1,), (0, 1), (1, 0, 1), (0, 1), (1, 1), (0, 1, 0, 1)]
    found = find_candidates(stream, vocabulary, config)
    assert found.words == [(0, 1), (1, 0, 1)]  # (1, 1) is too rare, (0, 1, 0, 1) too long
    assert [rows.tolist() for rows in found.starts] == [[0, 2, 7], [1, 6]]


def test_scores_prefer_frequent_narrow_and_connected_skills():
    rng = np.random.default_rng(0)
    # Rows 0-99: starts of all skills. Skill 0 ends there again; skill 1 ends far away and spread out.
    states = np.r_[rng.normal(0, 1, (100, 2)), rng.normal(0, 0.1, (50, 2)), rng.normal(9, 4, (50, 2))]
    candidates = Candidates([(0,) * 100, (1,) * 100], [np.arange(50), np.arange(50, 100)])
    terms = scores.state_terms(states, candidates, load_config("antmaze", ["score.neighbors=3"]))
    assert terms["D"][0] < terms["D"][1] and terms["C"][0] > terms["C"][1]
    ranks = scores.rank_score(np.array([3.0, 1000.0, 1.0]))
    assert ranks[1] > ranks[0] > ranks[2] and ranks[0] == pytest.approx(0)


def test_score_names(demos):
    def score(name, use=None):
        library_config = load_config("antmaze", [*SMALL, f"score.name={name}"])
        stream = token_stream([Tokenizer(library_config.tokenizer)
                               .fit(demos.actions, demos.all_actions).encode(piece)
                               for piece in demos.actions])
        vocabulary = learn_vocabulary(stream, 6, 50, 6, 3)
        pool = find_candidates(stream, vocabulary, library_config.candidates)
        eligible = np.arange(len(pool.words)) % 2 == 0
        return scores.score_candidates(use or demos, pool, eligible, library_config, 0)[0], eligible

    (handoff, eligible), (dealt, _) = score("handoff"), score("random")
    assert sorted(dealt[eligible]) == pytest.approx(sorted(handoff[eligible]))
    assert not np.allclose(dealt[eligible], handoff[eligible])
    np.testing.assert_array_equal(dealt[~eligible], handoff[~eligible])
    # ach only looks at the agent, handoff also at the objects
    other = dataclasses.replace(demos, state=np.random.default_rng(1).normal(size=demos.state.shape))
    np.testing.assert_array_equal(score("ach")[0], score("ach", other)[0])
    assert not np.allclose(handoff, score("handoff", other)[0])


def test_selection_takes_the_best_of_every_group_and_then_new_behaviour():
    config = load_config("antmaze", ["selection.library_size=3", "selection.similarity_weight=1"])
    score = np.array([5.0, 4.9, 1.0, 9.0, 4.5])
    groups = np.array([0, 0, 1, 1, 0])
    eligible = np.array([True, True, True, False, True])
    similar = np.eye(5)
    similar[0, 1] = similar[1, 0] = 1.0  # candidate 1 copies candidate 0
    assert select_grouped(score, groups, eligible, similar, config) == [0, 2, 4]
    config.selection.library_size = 5
    with pytest.raises(ValueError, match="eligible"):
        select_grouped(score, groups, eligible, similar, config)


@pytest.mark.parametrize("option", [
    "score.name=handoff", "score.name=achg", "score.name=frequency", "selection.rule=longest",
    "selection.rule=most_frequent", "candidates.length_rule=auto", "selection.groups=1"])
def test_library_round_trip(demos, option, tmp_path):
    config = load_config("antmaze", [*SMALL, option])
    library = build_library(demos, config)
    assert len({tuple(skill["tokens"]) for skill in library.skills}) == 8
    assert all(2 <= len(actions) <= 6 and actions.shape[1] == 2 for actions in library.actions)
    library.save(tmp_path / "library.json")
    loaded = Library.load(tmp_path / "library.json")
    assert loaded.skills == library.skills and loaded.config == library.config
    assert loaded.task_info == {"some": "information"} and "rl" not in loaded.config
    np.testing.assert_array_equal(loaded.centers, library.centers)
    assert build_library(demos, config).skills == library.skills


def test_baselines_ignore_the_score(demos):
    def chosen(rule):
        return build_library(demos, load_config("antmaze", [*SMALL, f"selection.rule={rule}"])).skills

    everything = build_library(demos, load_config("antmaze", [
        *SMALL, "selection.rule=longest", "selection.library_size=30"])).skills
    for rule, key in (("longest", lambda skill: len(skill["tokens"])), ("most_frequent", lambda s: s["F"])):
        values = [key(skill) for skill in chosen(rule)]
        assert values == sorted(values, reverse=True)
        assert values[-1] >= sorted(map(key, everything), reverse=True)[7]


# ------------------------------------------------------------------------------------------- tasks


def test_curriculum_opens_the_next_level_after_enough_success():
    config = load_config("arena", ["task.frontier_window=4", "task.frontier_trials=2"]).task
    curriculum = Curriculum(config, lowest=0, newest=0, highest=1)
    curriculum.record(0, True)
    assert curriculum.newest == 0  # one success is not enough
    curriculum.record(0, True)
    assert curriculum.newest == 1
    for _ in range(4):
        curriculum.record(0, True)  # easier levels do not count
    assert len(curriculum.results) == 0
    drawn = Counter(curriculum.draw(np.random.default_rng(i)) for i in range(300))
    assert set(drawn) == {0, 1} and drawn[1] > drawn[0]


def test_maze_distances():
    maze = SimpleNamespace(
        maze_map=[[1, 1, 1, 1, 1], [1, "r", 1, 0, 1], [1, 0, 0, "g", 1], [1, 1, 1, 1, 1]],
        maze_size_scaling=4.0, x_map_center=10.0, y_map_center=8.0)
    cells = cells_by_distance(maze.maze_map, (1, 1))
    assert cells == {0: [(1, 1)], 1: [(2, 1)], 2: [(2, 2)], 3: [(2, 3)], 4: [(1, 3)]}
    start = (4 * 1.5 - 10, 8 - 4 * 1.5)  # centre of cell (1, 1)
    around, straight = (PathLength(maze, walls)(start, (1, 3)) for walls in (True, False))
    assert straight == pytest.approx(2) and 2.4 < around < 3


def _turn(qpos, qvel, angle, free_joints, center=0.0):
    """Turn the world around `center`; free_joints: first qpos index of every free body."""
    qpos, qvel = qpos.copy(), qvel.copy()
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    for number, first in enumerate(free_joints):
        speed = first - number
        qpos[..., first:first + 2] = to_heading(qpos[..., first:first + 2] - center, -angle) + center
        qvel[..., speed:speed + 2] = to_heading(qvel[..., speed:speed + 2], -angle)
        w, x, y, z = np.moveaxis(qpos[..., first + 3:first + 7].copy(), -1, 0)
        qpos[..., first + 3:first + 7] = np.stack(
            [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], -1)
    return qpos, qvel


def _arena_state(rng):
    qpos, qvel = rng.normal(size=22), rng.normal(size=20)
    qpos[:2], qpos[15:17] = [9, 10], [10.5, 10.2]
    for first in (3, 18):
        qpos[first:first + 4] /= np.linalg.norm(qpos[first:first + 4])
    return qpos, qvel


@pytest.mark.parametrize("goal", [np.array([13.0, 11.0]), np.array([6.0, 9.0])])  # push, walk around
def test_arena_observation_turns_with_the_ant(goal):
    task = load_config("arena").task
    qpos, qvel = _arena_state(np.random.default_rng(0))
    before = arena.observe(qpos, qvel, goal, 500, task)
    turned = _turn(qpos, qvel, 0.7, free_joints=[0, 15], center=10.0)
    after = arena.observe(*turned, to_heading(goal - 10, -0.7) + 10, 500, task)
    absolute = np.isin(np.arange(45), [38, 39, 40, 41])  # positions in the arena
    assert before.shape == (45,) and before.dtype == np.float32
    np.testing.assert_allclose(after[~absolute], before[~absolute], atol=1e-5)
    assert not np.allclose(after[absolute], before[absolute])
    assert yaw_of(turned[0][3:7]) == pytest.approx(yaw_of(qpos[3:7]) + 0.7)


def test_arena_transition_ends_at_the_first_hit():
    config = load_config("arena")
    qpos, qvel = _arena_state(np.random.default_rng(0))
    path = np.repeat(qpos[None], 4, 0)
    path[:, 15] += [1, 2, 3, 4]  # the ball rolls along x
    record = arena.Record(7, qpos, qvel, 100, path, np.repeat(qvel[None], 4, 0))

    def potential(state, goal):
        return arena.potential(state, goal, config.task)

    goal = path[1, 15:17] + [0.4, 0]
    hit = arena.transition(record, goal, config)
    assert hit.skill == 7 and hit.discount == 0
    assert hit.reward == pytest.approx(10 * 0.999 - potential(qpos, goal))
    np.testing.assert_array_equal(hit.next_observation,
                                  arena.observe(path[1], qvel, goal, 98, config.task))
    goal = path[3, 15:17] + [5, 0]
    miss = arena.transition(record, goal, config)
    assert miss.discount == pytest.approx(0.999 ** 4)
    assert miss.reward == pytest.approx(
        0.999 ** 4 * potential(path[3], goal) - potential(qpos, goal))
    assert arena.transition(record._replace(remaining=4), goal, config).discount == 0


def test_hindsight_goals_come_from_the_same_or_a_later_skill():
    pairs = list(with_later_records([0, 1, 2], 50, np.random.default_rng(0)))
    assert Counter(first for first, _ in pairs) == {0: 50, 1: 50, 2: 50}
    assert all(later >= first for first, later in pairs)
    assert {later for first, later in pairs if first == 0} == {0, 1, 2}


# ---------------------------------------------------------------------------------------- training


def test_replay_keeps_the_newest_transitions():
    replay = Replay(3, 1, "cpu")
    replay.add(*(Transition(np.array([i]), i, i, np.array([i]), 0.5) for i in range(5)))
    observation, skill, reward, _, discount = replay.sample(200, np.random.default_rng(0))
    assert len(replay) == 3 and set(skill.tolist()) == {2, 3, 4}
    assert observation[:, 0].tolist() == reward.tolist() == skill.tolist()
    assert set(discount.tolist()) == {0.5}


class _Corridor:
    """Toy task: skill 1 goes one cell to the right, skill 0 one to the left; the goal is cell 3."""

    observation_size, cases = 4, ("corridor",)

    def __init__(self, config, library, training):
        self.skills = library.actions

    def reset(self, rng):
        self.cell, self.left, self.success = 0, 8, False
        return np.eye(4)[0]

    def start(self, case, index):
        return self.reset(None)

    def step(self, skill):
        before, self.left = np.eye(4)[self.cell], self.left - 1
        self.cell = max(self.cell + (1 if skill == 1 else -1), 0)
        self.success = self.cell == 3
        transition = Transition(before, skill, float(self.success), np.eye(4)[self.cell],
                                0.0 if self.success else 0.9)
        return Step(transition, self.success or self.left == 0, len(self.skills[skill]))

    def hindsight(self, rng):
        return ()

    def progress(self):
        return {"level": 1}

    def score(self, rates):
        return rates["corridor"]


@pytest.mark.parametrize("update_every", ["null", "4"])
def test_training_and_evaluation_commands(monkeypatch, tmp_path, capsys, update_every):
    for module in (training, evaluate_command):
        monkeypatch.setattr(module, "make_task", _Corridor)
    offline = dataclasses.asdict(load_config("arena", ["tokenizer.seed=99"]))
    Library(np.eye(2), [{"tokens": [0, 0]}, {"tokens": [1, 1]}], {},
            {name: offline[name] for name in train_command.LIBRARY_SECTIONS}, {}
            ).save(tmp_path / "library.json")
    run = tmp_path / "run"
    arguments = ["arena", str(tmp_path / "library.json"), str(run)]
    settings = ["rl.steps=2400", "rl.warmup=200", "rl.learning_rate=0.003", "rl.hidden=32",
                "rl.batch=32", "rl.log_every=1000", "evaluation.every=1000",
                "evaluation.keep_checkpoints=1", f"rl.update_every={update_every}"]
    train_command.main(arguments + settings)

    results = json.loads((run / "results.json").read_text())
    assert results["final_success"] == 1.0
    assert results["learning_speed"] == np.mean([r["score"] for r in results["evaluations"]])
    assert [r["step"] for r in results["evaluations"]] == [1000, 2000, 2400]
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert sum("score" in record for record in records) == 3
    logged = [record for record in records if "updates" in record]
    # 100 random skills first; then one update per skill, or one per 4 environment steps
    assert logged[-1]["updates"] == (901 if update_every == "null" else 450)
    assert len(list((run / "checkpoints").iterdir())) == 1
    assert load_config(run / "config.yaml").tokenizer.seed == 99  # as the library was built
    assert json.loads((run / "run.json").read_text())["ended_at"]

    capsys.readouterr()
    evaluate_command.main([str(run), "--episodes", "2"])
    assert json.loads(capsys.readouterr().out)["success"] == {"corridor": 1.0}

    with pytest.raises(FileExistsError):
        train_command.main(arguments + settings)
    with pytest.raises(SystemExit):  # the library exists already, so this could not have any effect
        train_command.main([*arguments[:2], str(tmp_path / "other"), "score.name=random"])
    with pytest.raises(SystemExit):  # library of another environment
        train_command.main(["kitchen", arguments[1], str(tmp_path / "other")])
    with pytest.raises(SystemExit):
        build_command.main(["arena", arguments[1]])
    assert not (tmp_path / "other").exists()


def test_one_command_builds_trains_and_evaluates(monkeypatch, tmp_path, demos, capsys):
    path = Path(__file__).resolve().parents[1] / "scripts/stitch.py"
    spec = importlib.util.spec_from_file_location("stitch_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build_command, "load_demos", lambda config: demos)
    for module in (training, evaluate_command):
        monkeypatch.setattr(module, "make_task", _Corridor)
    settings = [*SMALL, "tokenizer.seed=3", "rl.seed=4", "rl.steps=40", "rl.hidden=8", "rl.warmup=20",
                "rl.batch=4", "evaluation.every=20", "evaluation.final_episodes=2"]
    script.main(["train", "antmaze", *settings, "--ablation", "no_coverage"])
    folder = tmp_path / "runs/stitch_antmaze_no_coverage"
    assert Library.load(folder / "library_seed3.json").config["score"]["weight_c"] == 0
    (run,) = [path for path in folder.iterdir() if path.is_dir()]
    assert run.name.endswith("_seed4") and (run / "results.json").exists()
    evaluations = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert all(row["eval_return_mean"] == row["score"] for row in evaluations if "score" in row)
    capsys.readouterr()
    script.main(["evaluate", str(run), "--episodes", "1"])
    assert json.loads(capsys.readouterr().out)["episodes_per_case"] == 1
    with pytest.raises(SystemExit):  # the library file belongs to other settings
        script.main(["train", "antmaze", *settings, "--ablation", "no_coverage", "score.weight_d=1"])


# ------------------------------------------------------------------------- with the real simulators


def test_antmaze_task_with_simulator():
    pytest.importorskip("gymnasium_robotics")
    from stitch.tasks.antmaze import Task

    maze = [[1, 1, 1, 1, 1], [1, "r", 0, "g", 1], [1, 1, 1, 1, 1]]
    library = Library(np.zeros((1, 8)), [{"tokens": [0] * 5}], {
        "observation_mean": [0.0] * 29, "observation_std": [1.0] * 29,
        "simulator": {"id": "AntMaze_UMaze-v4", "max_episode_steps": 10,
                      "kwargs": {"maze_map": maze}}}, {}, {})
    config = load_config("antmaze", ["task.goal_cells=[[1, 2], [1, 3]]", "task.first_distance=1",
                                     "task.report_distance=2", "task.shaping_weight=0"])
    task = Task(config, library, training=True)
    observation = task.reset(None)
    assert observation.shape == (task.observation_size,) == (31,)
    first, second = task.step(0), task.step(0)
    assert (first.done, second.done, second.length) == (False, True, 5)
    assert second.transition.discount == 0.99  # the time limit does not end the task
    copies = list(task.hindsight(np.random.default_rng(0)))
    assert len(copies) == 2 * config.rl.hindsight
    assert all(copy.reward >= 1 for copy in copies[4:])  # goal: where the ant is after that skill
    assert task.cases == ["distance_1_cell_1_2", "distance_2_cell_1_3"]
    assert task.score({"distance_1_cell_1_2": 1.0, "distance_2_cell_1_3": 0.25}) == 0.25
    config.task.goal_cells.append([0, 0])  # a wall
    with pytest.raises(ValueError, match="goal_cells"):
        Task(config, library, training=True)


def test_arena_task_with_simulator():
    pytest.importorskip("ogbench")
    library = Library(np.zeros((1, 8)), [{"tokens": [0] * 5}], {}, {}, {})
    task = arena.Task(load_config("arena"), library, training=False)
    first = task.start("task_2", 3)
    result = task.step(0)
    state = task.simulator.qpos, task.simulator.qvel
    assert (result.done, result.length, task.remaining) == (False, 5, 995)
    np.testing.assert_array_equal(task.start("task_2", 3), first)  # same seed, same start
    assert not np.array_equal(task.start("task_2", 4), first)
    task.simulator.restore(*state, np.array([5.0, 6.0]))
    np.testing.assert_allclose(task.simulator.qpos, state[0])
    np.testing.assert_array_equal(task.simulator.goal, [5, 6])


def test_antmaze_large_goals_with_simulator():
    pytest.importorskip("gymnasium_robotics")
    from gymnasium_robotics.envs.maze.maps import LARGE_MAZE_DIVERSE_GR

    task = load_config("six_envs/antmaze_large").task
    cells = cells_by_distance(LARGE_MAZE_DIVERSE_GR, tuple(task.start_cell))
    distances = [next(d for d, places in cells.items() if tuple(goal) in places)
                 for goal in task.goal_cells]
    assert distances == [2, 4, 6, 8, 10, 12, 14]


@pytest.mark.parametrize("name", ["six_envs/pointmaze", "six_envs/cube", "six_envs/scene"])
def test_ogbench_task_with_simulator(name):
    pytest.importorskip("ogbench")
    from stitch.tasks.ogbench import Task

    config = load_config(name)
    size = 2 if name.endswith("pointmaze") else 5
    library = Library(np.zeros((1, size)), [{"tokens": [0] * 6}], {}, {}, {})
    task = Task(config, library, training=False)
    np.random.seed(0)
    first = task.start("task", 3)
    after = np.random.random()
    result = task.step(0)
    assert (result.done, result.length) == (False, 6) and first.shape == (task.observation_size,)
    assert result.transition.discount == pytest.approx(0.995 ** 6)
    assert result.transition.reward < 0  # conditions that are not met yet
    np.random.seed(0)
    assert after == np.random.random()  # the evaluation leaves the global generator alone
    np.testing.assert_array_equal(task.start("task", 3), first)  # same seed, same start
    assert not np.array_equal(task.start("task", 4), first)
