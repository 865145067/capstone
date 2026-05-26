"""Load YAML configs from ``configs/`` relative to the project root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_root() -> Path:
    return _PROJECT_ROOT


def config_path(name: str) -> Path:
    if not name.endswith((".yaml", ".yml")):
        name = f"{name}.yaml"
    return _PROJECT_ROOT / "configs" / name


def load_config(name: str) -> dict[str, Any]:
    path = config_path(name)
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def artifacts_dir() -> Path:
    cfg = load_config("runtime_config")
    rel = str(cfg.get("artifacts_dir", "artifacts"))
    return (_PROJECT_ROOT / rel).resolve()


def ensure_artifact_dirs() -> list[Path]:
    """Create ``artifacts/`` and ``artifacts/exports/`` (used by API uploads and stubs)."""
    base = artifacts_dir()
    out = [base, base / "exports"]
    for p in out:
        p.mkdir(parents=True, exist_ok=True)
    return out
