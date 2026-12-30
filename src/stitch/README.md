# The STITCH-RL code

One implementation of the method serves AntMaze, AntSoccer Arena, Franka Kitchen and OGBench
(PointMaze, Cube, Scene). Every value that an experiment may change is in [`configs/`](configs/).
Installation, data and the basic commands are in the [main README](../../README.md).

## Structure

The method has two stages. The first builds 32 skills from demonstrations, and the second learns with
RL when to use which skill. Only one file, `library.json`, passes between them.

```text
configs/<name>.yaml ─→ config.py (checks every key)
        │
        ▼
Stage 1  build the library      scripts/stitch.py library
         demos/    read the demonstrations into one common format
         skills/   tokenize → BPE → candidates → displacement filter → score → group → select
        │
        ▼  library.json: 32 skills and the settings they were built with
Stage 2  high-level RL          scripts/stitch.py train
         tasks/    simulator: run a skill, observations, rewards, curriculum, evaluation starts
         rl/       discrete SAC: choose skills, update the networks, evaluate regularly
        │
        ▼  run directory: settings, training log, checkpoints, results
Evaluate a checkpoint again     scripts/stitch.py evaluate
```

`skills/` and `rl/` contain no code for particular environments; the differences are in `configs/`,
`demos/` and `tasks/`. Stage 2 does not read the demonstrations: the statistics it needs, such as the
mean and standard deviation of the observations, are stored in `library.json`.

### Stage 1, in the order of execution

| File | What it does |
| --- | --- |
| `demos/antmaze.py`, `arena.py`, `kitchen.py`, `ogbench.py` | read a data set: actions and the states of the agent and the objects |
| `demos/ant.py` | the 27-dimensional state of the ant's body, shared by AntMaze and AntSoccer Arena |
| `demos/format.py` | the common format; drops steps with almost no motion and cuts the data into pieces |
| `skills/tokenizer.py` | actions → tokens with k-means on raw, smoothed or whitened actions |
| `skills/length.py` | with `candidates.length_rule: auto`, chooses long or ordinary skills from the demonstrations |
| `skills/bpe.py` | byte-pair encoding: merges the most frequent pair of neighbouring tokens again and again |
| `skills/candidates.py` | keeps sequences of suitable length and frequency and finds all their occurrences |
| `skills/effects.py` | displacement and mean effect of every candidate |
| `skills/scores.py` | the terms `F`, `D`, `C`, `S` and the scores built from them |
| `skills/selection.py` | displacement filter, grouping, best candidate per group, filling up |
| `skills/library.py` | calls the steps above and defines the format of `library.json` |

### Stage 2

| File | What it does |
| --- | --- |
| `tasks/base.py` | the interface of a task, discounting, hindsight pairs |
| `tasks/antmaze.py`, `arena.py`, `kitchen.py`, `ogbench.py` | run a skill; observations, rewards, shaping, hindsight; evaluation episodes |
| `tasks/curriculum.py` | unlocks the next level when the success rate is high enough |
| `tasks/maze.py` | cell distances in AntMaze and the path length used for shaping |
| `tasks/arena_starts.py` | start states of the AntSoccer curriculum; built once on first use (about 6 minutes), then reused |
| `rl/sac.py`, `rl/replay.py`, `rl/training.py` | networks and updates; replay buffer with one entry per skill; training loop and results |

`config.py` reads, overrides and checks the settings, and `geometry.py` holds the rotations. Seeding,
run records and checkpoints come from [`src/rlproj/`](../rlproj/).

## Commands with your own file names

`scripts/stitch.py` chooses the file names. To choose them yourself, call the three steps directly:

```sh
python -m stitch.build_library antmaze LIBRARY.json tokenizer.seed=1001
python -m stitch.train antmaze LIBRARY.json RUN_DIRECTORY rl.seed=76
python -m stitch.evaluate RUN_DIRECTORY --episodes 50
```

- `scripts/stitch.py` stores a library as `runs/stitch_<config>/library_seed<tokenizer.seed>.json` and
  opens a new directory next to it for every training run.
- `scripts/stitch.py train` stops with an error if the library was built with other settings.
- Existing libraries and run directories are never overwritten.

### Files of a run

| File | Content |
| --- | --- |
| `config.yaml` | all settings of the run; the stage 1 sections are copied from the library |
| `library.json` | copy of the skill library |
| `run.json` | commit, package versions, command, start and end time |
| `metrics.jsonl` | training statistics and the success rate of every evaluation (`eval_return_mean`) |
| `checkpoints/` | the newest `evaluation.keep_checkpoints` checkpoints |
| `results.json` | `final_success`, `learning_speed` and every evaluation |

`final_success` is the mean of the last `evaluation.final_evaluations` evaluations and
`learning_speed` the mean of all evaluations. Both are success rates between 0 and 1.

## Settings

| Configuration | Environment | Use |
| --- | --- | --- |
| `antmaze`, `arena`, `kitchen` | AntMaze medium, AntSoccer Arena, Franka Kitchen | main experiments |
| `six_envs/antmaze_medium`, `antmaze_large`, `kitchen`, `pointmaze`, `cube`, `scene` | six environments | ablations over six environments |

Two configurations of the same environment use different recipes, so their results cannot be compared
directly.

- Every key is written out in the YAML file, with a comment where the name is not enough.
  `extends: name` starts from another file and lists only the differences.
- A misspelled or missing key, or a wrong type, is an error.
- The sections `env` to `selection` define the library; `rl`, `evaluation` and `task` define the
  training.

### Variants and baselines

| Comparison | Setting |
| --- | --- |
| score on the full state (robot and objects), without `S` | `score.name=handoff` |
| score on the robot-only state, without `S` | `score.name=ach` |
| score on the robot-only state, with `S` | `score.name=achg` |
| random selection | `score.name=random`; `score.shuffle_draw=1` gives a second random library of the same pool |
| frequency only | `score.name=frequency` |
| rule of SaS (longest first, then merge order) | `selection.rule=longest` |
| most frequent segments, no filter and no groups | `selection.rule=most_frequent` |
| tokens without preprocessing | `tokenizer.transform=raw tokenizer.fit_on=all` |
| tokens from actions smoothed over 3 steps | `tokenizer.transform=smooth tokenizer.fit_on=kept` |
| tokens from whitened actions | `tokenizer.transform=whiten tokenizer.fit_on=all` |
| displacement filter | `eligibility.mobility_percentile=70`; `null` turns it off |
| second Kitchen recipe (6 to 10 steps) and the other two task sets | see the comments in `configs/kitchen.yaml` |

### Ablations

`scripts/stitch.py ... --ablation NAME` removes one component; the option can be repeated.

| Name | What is removed or changed |
| --- | --- |
| `no_gate` | the displacement filter |
| `no_handoff` | `D` and `C`, so only the frequency `F` is left |
| `no_dispersion`, `no_coverage`, `no_frequency` | `D`, `C` or `F` |
| `no_classes` | the behaviour groups |
| `no_diversity` | the penalty for similar skills when filling up |
| `raw_tokens`, `full_whitening` | no whitening, or full instead of partial whitening |
| `no_gate_no_handoff` | the filter, `D` and `C` |

### Seeds of the main experiments

Every `tokenizer.seed` gives one pool of candidate skills, which is the statistical unit of the
comparisons with random selection.

| Configuration | `tokenizer.seed` | `rl.seed` |
| --- | --- | --- |
| `antmaze` | 1001, 1004, 1026, 1032, 1034, 1035 | 76 |
| `arena` | 8 to 119 | `tokenizer.seed` + 64 |
| `kitchen`, both recipes | 1 to 7 | several per pool, over three task sets |

### How the main configurations differ

| Setting | `antmaze` | `arena` | `kitchen` |
| --- | --- | --- | --- |
| tokens | 16, raw actions | 64, smoothed over 3 steps | 18, partially whitened |
| actions used by k-means (`tokenizer.fit_on`) | all | after the motion filter | after the motion filter |
| skill length | 6 to 10 steps | 6 to 10 steps | 13 to 15 steps |
| displacement filter | drops the lowest 30% | drops the lowest 25% | keeps the 48 largest |
| score (`score.name`) | `handoff` | `achg` | `handoff` |
| random selection permutes the scores of | candidates that pass the filter | all candidates | all candidates |
| discount | 0.99 per skill | 0.999 per step | 0.995 per step |
| updates | 1 per skill | 1 per skill | 1 per 4 steps |
| hindsight copies | 4, added before the update | 4, added after the update | none |

## Changing the code

| Goal | Where |
| --- | --- |
| another value | a YAML file in `configs/`, or `section.key=value` after the command |
| another score | `score_candidates` in `skills/scores.py`; `ScoreConfig.name` in `config.py` |
| another tokenizer | `skills/tokenizer.py`; `TokenizerConfig.transform` in `config.py` |
| another OGBench data set | one line in `COLUMNS` in `demos/ogbench.py` |
| another environment | `demos/<name>.py` (`load`), `tasks/<name>.py` (`Task`, interface in `tasks/base.py`), `configs/<name>.yaml`, `TASK_CONFIGS` in `config.py` |

Then run `python -m pytest tests/test_stitch.py`. The tests use small artificial data and need no
demonstrations. With a simulator installed, they also cover AntMaze, or AntSoccer Arena and the OGBench
tasks. The Kitchen task has no tests.

## Behaviour kept from the original experiments

1. **The shaping distance in AntMaze ignores walls.** `task.shaping_walls=true` uses the path around
   the walls.
2. **The sign of the ant's orientation is not normalized.** The quaternions q and −q are the same pose
   but count as different states in `D`, `C` and `S`. The effect is small: with normalized signs, 30 to
   32 of the 32 skills stay the same in the six AntMaze pools, and 31 in one AntSoccer pool.
3. **Libraries are built with a single thread.** The k-means centres depend slightly on the number of
   threads, which can change the selected skills.
4. **For OGBench data, the token centres include the last action of every demonstration**, which was
   recorded but never executed.

## What has been checked

- Skill libraries from this code are identical to those of the original research code, skill by skill
  and in the same order (AntMaze, AntSoccer Arena, Kitchen, PointMaze, Cube and Scene). For PointMaze,
  Cube and Scene, this check used small artificial data sets.
- Short training runs (4,000 to 24,000 steps on the CPU) give the same network weights as the original
  code, bit by bit.
- **Not checked:** training of full length and training on a GPU (`rl.device=cuda`).
- `learning_speed` in AntMaze differs slightly from the reported value, because the original code
  used other start seeds and fewer episodes during training.
