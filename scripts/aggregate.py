"""Summarize final evaluation returns across runs and draw learning curves."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from rlproj.eval.stats import summarize


def nested(data, key):
    for part in key.split("."):
        if not isinstance(data, dict) or part not in data:
            raise ValueError(f"Missing grouping key: {key}")
        data = data[part]
    return data


def aggregate(exp, runs, group_keys):
    groups = defaultdict(list)
    curves = defaultdict(lambda: defaultdict(list))
    for run in sorted(runs):
        config_file, metrics_file = run / "config.yaml", run / "metrics.jsonl"
        if not config_file.is_file() or not metrics_file.is_file():
            continue
        config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        records = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        records = [row for row in records if "eval_return_mean" in row]
        if not records:
            continue
        label = ", ".join(f"{key}={nested(config, key)}" for key in group_keys) if group_keys else "all"
        groups[label].append(float(records[-1]["eval_return_mean"]))
        for row in records:
            curves[label][int(row["step"])].append(float(row["eval_return_mean"]))
    if not groups:
        raise ValueError(f"No evaluation metrics found for {exp}")
    output = Path("results") / exp
    output.mkdir(parents=True, exist_ok=True)
    lines = [f"# {exp}", "", "Final evaluation return; each run contributes one seed-level mean.",
             "Bootstrap percentile 95% CI estimates the mean across runs; one run is not evidence of variability.", "",
             "| Group | Runs | Mean | Std (sample) | 95% CI | IQM |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, values in sorted(groups.items()):
        s = summarize(values)
        label = label.replace("|", "\\|").replace("\n", " ")
        std = f"{s['std']:.2f}" if s["std"] is not None else "N/A"
        lines.append(f"| {label} | {s['n']} | {s['mean']:.2f} | {std} | [{s['ci_low']:.2f}, {s['ci_high']:.2f}] | {s['iqm']:.2f} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, ax = plt.subplots()
    for label, points in sorted(curves.items()):
        steps = sorted(points)
        ax.plot(steps, [np.mean(points[x]) for x in steps], label=label)
    ax.set(xlabel="Training steps", ylabel="Mean evaluation return", title=exp)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=120)
    plt.close(fig)
    print(f"Wrote {output / 'summary.md'} and {output / 'learning_curves.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Run directories; default: discover runs/")
    parser.add_argument("--exp", help="Select an experiment, or name output when passing runs")
    parser.add_argument("--group-by", nargs="*", default=[], metavar="KEY", help="Dotted config keys for ablations")
    args = parser.parse_args()
    if args.runs:
        names = {run.parent.name for run in args.runs}
        if len(names) != 1 and not args.exp:
            parser.error("Use --exp when runs come from different experiments")
        name = args.exp or next(iter(names))
        aggregate(name, args.runs, args.group_by)
    else:
        root = Path("runs")
        experiments = [root / args.exp] if args.exp else sorted(p for p in root.glob("*") if p.is_dir())
        if not experiments:
            parser.error("No experiments found under runs/")
        for exp in experiments:
            aggregate(exp.name, [p for p in exp.glob("*") if p.is_dir()], args.group_by)


if __name__ == "__main__":
    main()
