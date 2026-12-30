"""Capture run provenance without changing Git configuration."""
import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_info() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False)
        return (commit.stdout.strip() if commit.returncode == 0 else None,
                bool(status.stdout.strip()) if status.returncode == 0 else None)
    except OSError:
        return None, None


def start_run(directory: str | Path, argv: list[str] | None = None) -> dict:
    commit, dirty = git_info()
    versions = {}
    for name in ("numpy", "torch", "gymnasium", "PyYAML", "matplotlib"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    info = {"git_commit": commit, "git_dirty": dirty, "python": platform.python_version(),
            "packages": versions, "hostname": socket.gethostname(),
            "command": list(sys.argv if argv is None else argv), "started_at": now(), "ended_at": None}
    write_run(directory, info)
    return info


def write_run(directory: str | Path, info: dict) -> None:
    (Path(directory) / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def finish_run(directory: str | Path, info: dict) -> None:
    info["ended_at"] = now()
    write_run(directory, info)
