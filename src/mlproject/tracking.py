"""Small helpers that make every MLflow run traceable to its code, data and parameters."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path


def git_sha() -> str:
    """Short SHA of the current Git commit, or "no-git" outside a repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


def data_hash(path: str) -> str:
    """md5 recorded by DVC in the pointer file, or the md5 of the file itself as a fallback."""
    pointer = Path(path + ".dvc")
    if pointer.exists():
        match = re.search(r"md5:\s*([0-9a-f]{32})", pointer.read_text())
        if match:
            return match.group(1)
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def flatten(d: dict, prefix: str = "") -> dict:
    """Flatten nested parameters: {"model": {"max_depth": 6}} -> {"model.max_depth": 6}."""
    flat: dict = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat
