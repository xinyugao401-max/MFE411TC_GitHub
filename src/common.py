"""Shared configuration and file utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a JSON configuration file."""
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    required = {"input_csv", "prepared_csv", "target_column", "task"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing configuration fields: {sorted(missing)}")
    if config["task"] not in {"classification", "regression"}:
        raise ValueError("'task' must be either 'classification' or 'regression'.")
    return config


def resolve_path(value: str | Path) -> Path:
    """Resolve a repository-relative path to an absolute path."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def write_json(payload: Any, output_path: str | Path) -> Path:
    """Write human-readable JSON and create parent directories as needed."""
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, default=str)
    return path

