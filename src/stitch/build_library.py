"""Build a skill library from the demonstrations of one environment.

    python -m stitch.build_library antmaze runs/stitch/antmaze_1001/library.json tokenizer.seed=1001
"""
import argparse
import json
from pathlib import Path

from rlproj.runinfo import git_info, now

from .config import load_config
from .demos import load_demos
from .skills.library import build_library


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="antmaze, arena, kitchen or the path of a YAML file")
    parser.add_argument("output", type=Path, help="JSON file to write")
    parser.add_argument("overrides", nargs="*", metavar="section.key=value")
    options = parser.parse_args(arguments)
    if options.output.exists():
        parser.error(f"{options.output} already exists")
    config = load_config(options.config, options.overrides)
    library = build_library(load_demos(config), config)
    commit, dirty = git_info()
    library.provenance = {"git_commit": commit, "git_dirty": dirty, "created_at": now()}
    library.save(options.output)
    print(json.dumps(library.summary))
    print(f"{len(library.skills)} skills -> {options.output}")


if __name__ == "__main__":
    main()
