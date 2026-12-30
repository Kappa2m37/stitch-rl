"""Train the high-level policy on a skill library.

    python -m stitch.train antmaze LIBRARY.json RUN_DIRECTORY rl.seed=76

The run directory receives config.yaml, library.json, run.json (code and package versions),
metrics.jsonl, checkpoints/ and results.json. An existing directory is never overwritten.
"""
import argparse
import dataclasses
import shutil
from pathlib import Path

from rlproj.runinfo import finish_run, start_run

from .config import LIBRARY_SECTIONS, load_config, parse_config, save_config
from .rl.training import train
from .skills.library import Library


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="antmaze, arena, kitchen or the path of a YAML file")
    parser.add_argument("library", type=Path, help="JSON file written by stitch.build_library")
    parser.add_argument("directory", type=Path, help="new directory for the results")
    parser.add_argument("overrides", nargs="*", metavar="section.key=value",
                        help="sections rl, evaluation and task")
    options = parser.parse_args(arguments)
    config, library = load_config(options.config, options.overrides), Library.load(options.library)
    for item in options.overrides:
        if item.split(".")[0] in LIBRARY_SECTIONS:
            parser.error(f"{item} has no effect here: it is an option of stitch.build_library")
    if library.config["env"] != config.env:
        parser.error(f"the library is for {library.config['env']}, not for {config.env}")
    # The run remembers how its library was really built, whatever the YAML file says now.
    config = parse_config({**dataclasses.asdict(config), **library.config})

    options.directory.mkdir(parents=True)
    save_config(config, options.directory / "config.yaml")
    shutil.copyfile(options.library, options.directory / "library.json")
    info = start_run(options.directory)
    try:
        results = train(config, library, options.directory)
    finally:
        finish_run(options.directory, info)
    print(f"final success {results['final_success']:.3f}, learning speed "
          f"{results['learning_speed']:.3f} -> {options.directory / 'results.json'}")


if __name__ == "__main__":
    main()
