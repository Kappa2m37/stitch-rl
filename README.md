# STITCH-RL: Skill Tokenization Incorporating Terminal-state Consistency for Handoffs

Hao-En "Ian" Mei\*, Chen-Yang "Anderson" Cheng\*, Jia-Hong "Kenneth" Lin\*, Yan Wa "Sean" Lung\*
(\*equal contribution)

Department of Electrical Engineering, National Taiwan University

Skills help reinforcement learning agents explore under sparse rewards, but only if they can be
executed in succession. STITCH-RL tokenizes demonstrations into candidate skills and selects a small
library with a **handoff score**. The score favors skills that end in consistent states, end close to
where other skills start, have been started from diverse states, and occur often. It is computed from
the demonstrations alone, without training a neural network. A high-level policy then learns with
discrete soft actor-critic (SAC) which skill to run in each state.

![The STITCH-RL pipeline](assets/method-overview.png)

The library is built in this order: actions become tokens (k-means), byte-pair encoding finds token
sequences that recur, a displacement filter drops candidates that barely move, and the handoff score
together with grouping selects 32 skills:

```text
H(w) = -λ_D rz(D(w)) + λ_C rz(C(w)) + λ_S rz(S(w)) + rz(F(w))
```

`D` is the dispersion of the terminal states, `C` the density of other skills' initial states around
them, `S` the dispersion of the initial states, `F` the frequency, and `rz` a rank transform.
[src/stitch/README.md](src/stitch/README.md) explains the code, all settings and the ablations.

## Installation

The simulators need different versions of mujoco, so each group of environments has its own Python
environment. Run everything from the root of the repository.

| Environments | Commands |
| --- | --- |
| AntMaze (mujoco 3.17.0) | `conda env create -f envs/antmaze.yml`<br>`conda activate stitch-antmaze`<br>`pip install -e '.[dev]'` |
| Franka Kitchen (mujoco 3.2.7) | `conda env create -f envs/kitchen.yml`<br>`conda activate stitch-kitchen`<br>`pip install -e '.[dev]'` |
| AntSoccer Arena, PointMaze, Cube, Scene (mujoco 3.1.6) | `conda create -n stitch-ogbench python=3.10`<br>`conda activate stitch-ogbench`<br>`pip install -e '.[ogbench,dev]'` |

For the tests alone, `pip install -e '.[dev]'` is enough; tests that need a simulator are skipped:

```sh
python -m ruff check .
python -m pytest
```

On a machine without a display, set `MUJOCO_GL=egl` if the OGBench environments do not start.

## Data

| Environments | Command | Where it is read from |
| --- | --- | --- |
| AntMaze | `minari download D4RL/antmaze/medium-diverse-v1` (large: `D4RL/antmaze/large-diverse-v1`) | the Minari folder; `MINARI_DATASETS_PATH` changes it |
| Franka Kitchen | `minari download D4RL/kitchen/mixed-v2` | same |
| AntSoccer Arena | `python -c "import ogbench; ogbench.download_datasets(['antsoccer-arena-navigate-v0'], 'data/ogbench')"` | `demos.dataset` in `src/stitch/configs/arena.yaml` |
| PointMaze, Cube, Scene | `python -c "import ogbench; ogbench.download_datasets(['pointmaze-large-navigate-v0', 'cube-single-play-v0', 'scene-play-v0'])"` | `~/.ogbench/data`; `OGBENCH_DATASETS_PATH` changes it |

## Running

`antmaze` is the name of a configuration in `src/stitch/configs/`; the others are `arena`, `kitchen`
and `six_envs/{antmaze_medium,antmaze_large,kitchen,pointmaze,cube,scene}`.

```sh
python scripts/stitch.py library  antmaze tokenizer.seed=1001              # build a skill library
python scripts/stitch.py train    antmaze tokenizer.seed=1001 rl.seed=76   # train on it (builds it if it is missing)
python scripts/stitch.py evaluate runs/stitch_antmaze/<run> --episodes 50  # evaluate the newest checkpoint again
python scripts/aggregate.py --exp stitch_antmaze                           # combine the runs of several seeds
```

- `section.key=value` changes a setting for one command, for example `score.name=random` for random
  selection or `selection.rule=longest` for the rule of Subwords as Skills (SaS).
- `--ablation NAME` removes one component, for example `--ablation no_gate`.
- Training takes 4M environment steps in AntMaze, 6M in AntSoccer Arena, 0.75M in Kitchen and 1M in
  PointMaze, Cube and Scene. It runs on the CPU unless `rl.device=cuda` is given.
- `runs/` and `results/` are not tracked by git.

The seeds of the main experiments are listed in
[src/stitch/README.md](src/stitch/README.md#seeds-of-the-main-experiments).

## Results

These numbers come from our report. They were produced with the original research code, **not** with
this cleaned-up repository (see [Known limitations](#known-limitations)). Brackets are 95% confidence
intervals (CIs). The success metrics differ between environments and are not comparable across rows.

**Against existing selection rules**, over *n* training runs. The baseline is SaS, or the 32 most
frequent segments in PointMaze large and Cube, where SaS was not run.

| Environment | STITCH-RL | Baseline | Difference | *n* |
| --- | ---: | ---: | ---: | ---: |
| AntMaze medium | 0.778 | 0.312 | +0.465 [0.189, 0.741] | 5 |
| AntMaze large | 0.198 | 0.005 | +0.193 [0.109, 0.276] | 10 |
| PointMaze large | 0.225 | 0.019 | +0.206 [0.152, 0.259] | 10 |
| Kitchen | 0.543 | 0.444 | +0.099 [−0.033, 0.231] | 30 |
| Cube | 0.081 | 0.000 | +0.081 [0.025, 0.138] | 20 |

**Against random selection** after the same filter and grouping, over candidate pools (one k-means
seed each). Random selection is a strong baseline here: only AntMaze shows a clear improvement.

| Environment | Pools | STITCH-RL variant | STITCH-RL | Random | Difference |
| --- | ---: | --- | ---: | ---: | ---: |
| AntMaze medium | 6 | without `S` | 0.950 | 0.655 | +0.295 [0.192, 0.397] |
| AntSoccer Arena | 112 | full state, without `S` | 0.780 | 0.815 | −0.035 [−0.062, −0.009] |
| AntSoccer Arena | 112 | robot-only state, with `S` | 0.830 | 0.815 | +0.015 [−0.005, 0.036] |
| Kitchen | 14 | full state, without `S` | 0.369 | 0.331 | +0.038 [−0.019, 0.095] |

## Known limitations

- This is a cleaned-up version of the research code. Its skill libraries and short training runs were
  compared with the original code and are identical. **No training of full length has been run with
  it, and it has not been run on a GPU**, so we do not claim yet that it reproduces the numbers above.
- In AntMaze, the distance used for reward shaping ignores walls by default, as in all runs of the
  report. `task.shaping_walls=true` uses the path around the walls.
- The tests do not cover the Kitchen task.
- An interrupted training run cannot be resumed.
- The skills are executed open-loop: once a skill has started, it is not corrected.

## Citation

If you use this code, please cite it with the entry below; [CITATION.cff](CITATION.cff) has the same
information.

```bibtex
@misc{stitchrl2026,
  title  = {{STITCH-RL}: Skill Tokenization Incorporating Terminal-state Consistency for Handoffs},
  author = {Mei, Hao-En and Cheng, Chen-Yang and Lin, Jia-Hong and Lung, Yan Wa},
  year   = {2026},
  note   = {Course project, National Taiwan University},
  url    = {https://github.com/Kappa2m37/stitch-rl}
}
```

## License

[MIT](LICENSE)

## Acknowledgements

We build on the demonstrations and simulators of
[D4RL](https://github.com/Farama-Foundation/D4RL),
[Minari](https://minari.farama.org/),
[OGBench](https://github.com/seohongpark/ogbench) and
[Gymnasium-Robotics](https://robotics.farama.org/). The idea of extracting skills with byte-pair
encoding comes from [Subwords as Skills](https://arxiv.org/abs/2309.04459).
