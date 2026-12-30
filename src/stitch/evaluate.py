"""Evaluate a checkpoint of a finished or running training again and print the success rates.

    python -m stitch.evaluate RUN_DIRECTORY --episodes 50
"""
import argparse
import json
from pathlib import Path

from rlproj.checkpoint import load_checkpoint

from .config import load_config
from .rl.sac import DiscreteSAC
from .rl.training import evaluate
from .skills.library import Library
from .tasks import make_task


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="directory written by stitch.train")
    parser.add_argument("--checkpoint", type=Path, help="default: the newest one of the run")
    parser.add_argument("--episodes", type=int,
                        help="per goal or official task; default: evaluation.final_episodes")
    options = parser.parse_args(arguments)
    config = load_config(options.directory / "config.yaml")
    checkpoint = options.checkpoint or max((options.directory / "checkpoints").glob("step_*.pt"))
    episodes = options.episodes or config.evaluation.final_episodes
    task = make_task(config, Library.load(options.directory / "library.json"), training=False)
    agent = DiscreteSAC(task.observation_size, len(task.skills), config.rl)
    agent.load(load_checkpoint(checkpoint, config.rl.device))
    result = {"checkpoint": str(checkpoint), "episodes_per_case": episodes,
              **evaluate(task, agent, episodes)}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
