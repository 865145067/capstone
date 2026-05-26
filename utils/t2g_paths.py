"""Paths for text→gesture retrieval from `configs/generation_config.yaml`."""

from __future__ import annotations

from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[1]
_GEN_CFG = _ROOT / "configs" / "generation_config.yaml"


def get_t2g_retrieval_paths() -> tuple[Path, Path]:
    """Return (manifest_tsv, videos_root) with repo defaults if yaml missing."""
    default_m = Path("D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/manifests/train.tsv")
    default_v = Path("D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/videos")
    if not _GEN_CFG.is_file():
        return default_m, default_v
    with open(_GEN_CFG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    m = Path(str(cfg.get("t2g_retrieval_manifest", default_m)))
    v = Path(str(cfg.get("t2g_retrieval_videos_root", default_v)))
    return m, v
