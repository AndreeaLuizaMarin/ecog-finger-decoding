"""Where results come from: the software and commit behind each file, and a log of every look at the test labels."""

from __future__ import annotations

import datetime
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
import torch

LOOK_LOG = "results/test_looks.jsonl"


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_state() -> dict:
    """The current commit, and whether tracked files other than the log itself differ from it."""
    changed = _git("status", "--porcelain", "--untracked-files=no", "--", ":/", f":(top,exclude){LOOK_LOG}")
    return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(changed)}


def environment(threads: int | None = None) -> dict:
    """Software versions, platform and commit, stored with the results."""
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        **git_state(),
    }
    if threads is not None:
        env["threads"] = threads
    return env


def record_test_look(purpose: str, detail: dict | None = None, path: str | Path = LOOK_LOG) -> None:
    """Append one look at the test labels to the log. Every script that reads them calls this."""
    entry = {
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "purpose": purpose,
        **git_state(),
        **(detail or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
