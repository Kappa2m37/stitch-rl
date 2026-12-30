"""The training loop, shared by all environments."""
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from rlproj.checkpoint import save_checkpoint
from rlproj.logging_utils import MetricLogger
from rlproj.seeding import seed_all

from ..tasks import make_task
from .replay import Replay
from .sac import DiscreteSAC


def evaluate(task, agent, episodes):
    """Greedy episodes from fixed start states: success rate of every case and the score of the task."""
    rates = {}
    for case in task.cases:
        successes = 0
        for index in range(episodes):
            observation, done = task.start(case, index), False
            while not (done or task.success):
                transition, done, _ = task.step(agent.act(observation, greedy=True))
                observation = transition.next_observation
            successes += task.success
        rates[case] = successes / episodes
    return {"success": rates, "score": task.score(rates)}


def train(config, library, directory):
    """Train a policy that picks the next skill.

    Writes metrics.jsonl (training statistics and evaluations), checkpoints/ and results.json, and
    returns the content of the latter: `final_success` is the mean score of the last
    `evaluation.final_evaluations` evaluations, `learning_speed` the mean score of all evaluations.
    """
    rl, evaluation = config.rl, config.evaluation
    seed_all(rl.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(rl.seed)
    task = make_task(config, library, training=True)
    evaluation_task = make_task(config, library, training=False)
    agent = DiscreteSAC(task.observation_size, len(task.skills), rl)
    replay = Replay(rl.buffer, task.observation_size, rl.device)
    logger = MetricLogger(directory)

    def warm():
        return (steps if rl.warmup_unit == "steps" else len(replay)) >= rl.warmup

    steps = updates = episodes = credit = 0
    next_log, statistics, successes, results = rl.log_every, [], deque(maxlen=100), []
    observation = task.reset(rng)
    schedule = [*range(evaluation.every, rl.steps, evaluation.every), rl.steps]
    for number, target in enumerate(schedule, 1):
        while steps < target:
            skill = agent.act(observation) if warm() else int(rng.integers(len(task.skills)))
            transition, done, length = task.step(skill)
            replay.add(transition)
            steps += length
            if done and rl.hindsight_first:
                replay.add(*task.hindsight(rng))
            if warm():
                count = 1
                if rl.update_every is not None:
                    count, credit = divmod(credit + length, rl.update_every)
                statistics += [agent.update(replay.sample(rl.batch, rng)) for _ in range(count)]
                updates += count
            if done and not rl.hindsight_first:
                replay.add(*task.hindsight(rng))
            if done:
                episodes += 1
                successes.append(task.success)
            observation = task.reset(rng) if done else transition.next_observation
            if steps >= next_log:
                next_log += rl.log_every
                means = {name: float(np.mean([row[name] for row in statistics]))
                         for name in (statistics[0] if statistics else ())}
                recent = float(np.mean(successes)) if successes else None
                logger.log({"step": steps, "episodes": episodes, "updates": updates,
                            "training_success": recent, **task.progress(), **means})
                statistics = []

        final = number > len(schedule) - evaluation.final_evaluations
        count = evaluation.final_episodes if final else evaluation.episodes
        results.append({"step": steps, "episodes_per_case": count,
                        **evaluate(evaluation_task, agent, count)})
        # scripts/aggregate.py merges seeds by this name.
        logger.log({**results[-1], "eval_return_mean": results[-1]["score"]})
        print(json.dumps(results[-1]), flush=True)
        save_checkpoint(agent.state(), Path(directory) / "checkpoints", steps,
                        evaluation.keep_checkpoints)

    scores = [result["score"] for result in results]
    summary = {"final_success": float(np.mean(scores[-evaluation.final_evaluations:])),
               "learning_speed": float(np.mean(scores)), "evaluations": results}
    (Path(directory) / "results.json").write_text(json.dumps(summary, indent=1) + "\n",
                                                  encoding="utf-8")
    return summary
