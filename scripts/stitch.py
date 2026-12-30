"""STITCH from demonstrations to a trained policy, with file names chosen automatically.

  python scripts/stitch.py library  antmaze tokenizer.seed=1001     build a skill library
  python scripts/stitch.py train    antmaze rl.seed=76              train on it (builds it if it is missing)
  python scripts/stitch.py evaluate runs/stitch_antmaze/<run>       evaluate the newest checkpoint again

The configuration is a name in src/stitch/configs/ (antmaze, arena, kitchen, six_envs/cube, ...) or the
path of a YAML file. section.key=value changes a setting, --ablation NAME removes one component.
To choose the file names yourself use stitch.build_library, stitch.train and stitch.evaluate.
"""
import argparse
import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlproj.runinfo import git_info
from stitch import build_library, evaluate, train
from stitch.config import ABLATIONS, LIBRARY_SECTIONS, load_config
from stitch.skills.library import Library


def experiment_name(target, ablations):
    path = Path(target)
    parts = [path.stem] if path.suffix else path.parts
    return "_".join(["stitch", *parts, *ablations])


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["library", "train", "evaluate"])
    parser.add_argument("target", help="configuration; for evaluate the directory of a run")
    parser.add_argument("overrides", nargs="*", metavar="section.key=value")
    parser.add_argument("--ablation", action="append", default=[], choices=sorted(ABLATIONS))
    parser.add_argument("--library", type=Path,
                        help="library file; default: runs/<experiment>/library_seed<tokenizer.seed>.json")
    parser.add_argument("--episodes", type=int, help="evaluate: episodes per goal or official task")
    options = parser.parse_intermixed_args(arguments)

    if options.command == "evaluate":
        if options.overrides or options.ablation or options.library:
            parser.error("evaluate uses the settings and the library of the run")
        episodes = ["--episodes", str(options.episodes)] if options.episodes else []
        evaluate.main([options.target, *episodes])
        return

    overrides = [item for name in options.ablation for item in ABLATIONS[name]] + options.overrides
    config = load_config(options.target, overrides)
    folder = Path("runs") / experiment_name(options.target, options.ablation)
    library = options.library or folder / f"library_seed{config.tokenizer.seed}.json"
    offline = [item for item in overrides if item.split(".")[0] in LIBRARY_SECTIONS]
    if options.command == "library" or not library.exists():
        build_library.main([options.target, str(library), *offline])
    if options.command == "library":
        return
    settings = dataclasses.asdict(config)
    built = Library.load(library).config
    different = [name for name in LIBRARY_SECTIONS if built[name] != settings[name]]
    if different:
        parser.error(f"{library} was built with other settings ({', '.join(different)}): "
                     "name another file with --library")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    commit = (git_info()[0] or "uncommitted")[:8]
    online = [item for item in overrides if item not in offline]
    train.main([options.target, str(library), str(folder / f"{stamp}_{commit}_seed{config.rl.seed}"),
                *online])


if __name__ == "__main__":
    main()
