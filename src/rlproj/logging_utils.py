"""Append JSONL metrics and optionally mirror numeric values to TensorBoard."""
import csv
import json
from pathlib import Path


class MetricLogger:
    def __init__(self, directory: str | Path, tensorboard: bool = False):
        self.path = Path(directory) / "metrics.jsonl"
        self.writer = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(Path(directory) / "tensorboard"))
            except ImportError:
                pass

    def log(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        if self.writer is not None:
            for key, value in record.items():
                if isinstance(value, (int, float)) and key != "step":
                    self.writer.add_scalar(key, value, record.get("step", 0))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


def export_csv(jsonl: str | Path, output: str | Path) -> None:
    rows = [json.loads(line) for line in Path(jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = sorted({key for row in rows for key in row})
    with Path(output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
