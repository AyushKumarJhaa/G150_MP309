"""Configuration loading and integrity helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the repository root if not absolute."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load pipeline parameters from YAML using yaml.safe_load."""
    resolved = resolve_path(params_path)
    with resolved.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def file_sha256(file_path: str | Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    resolved = resolve_path(file_path)
    with resolved.open("rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()
