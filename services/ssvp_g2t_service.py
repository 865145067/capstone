from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SSVP_G2T_CFG = _PROJECT_ROOT / "configs" / "ssvp_g2t_config.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class SsvpG2tService:
    """Sign-to-text using SSVP feature files + manifest caption or SignT5 (WSL)."""

    def __init__(self) -> None:
        self._cfg = _load_yaml(_SSVP_G2T_CFG)
        self._stem_to_caption: dict[str, str] | None = None

    def _ensure_manifest(self) -> None:
        if self._stem_to_caption is not None:
            return
        manifest = Path(str(self._cfg.get("manifest_tsv", "")))
        out: dict[str, str] = {}
        if manifest.is_file():
            lines = manifest.read_text(encoding="utf-8", errors="ignore").splitlines()
            for line in lines[1:]:
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                name = parts[0].strip()
                cap = parts[2].strip()
                stem = Path(name).stem
                if stem:
                    out[stem] = cap
        self._stem_to_caption = out

    def resolve_feature_path(self, video_path: str | Path) -> Path | None:
        stem = Path(video_path).stem
        root = Path(str(self._cfg.get("features_root", "")))
        epoch = int(self._cfg.get("feature_epoch", 0))
        if not stem or not root.is_dir():
            return None
        prefix = stem[:5]
        fp = root / str(epoch) / prefix / f"{stem}.pt"
        return fp if fp.is_file() else None

    def caption_from_manifest(self, video_path: str | Path) -> str | None:
        self._ensure_manifest()
        stem = Path(video_path).stem
        return (self._stem_to_caption or {}).get(stem)

    def translate_manifest(self, video_path: str | Path) -> tuple[str, str]:
        """Return (english_text, meta_line)."""
        cap = self.caption_from_manifest(video_path)
        feat = self.resolve_feature_path(video_path)
        if cap is not None:
            feat_ok = "feature .pt present" if feat else "feature .pt missing (run extraction)"
            return cap, f"SSVP demo: manifest caption ({feat_ok})"
        return (
            "Unknown: video id not in demo manifest or unreadable path.",
            "SSVP demo: no manifest match",
        )

    def translate_wsl(self, video_path: str | Path) -> tuple[str, str]:
        ckpt = self._cfg.get("translation_checkpoint")
        if not ckpt or not Path(str(ckpt)).is_file():
            return (
                "SSVP WSL translation skipped: set ssvp_g2t_config.translation_checkpoint to a .pth file.",
                "SSVP WSL: no checkpoint",
            )
        feat = self.resolve_feature_path(video_path)
        if feat is None:
            stem = Path(video_path).stem
            return (
                f"No extracted features for `{stem}` under features_root (epoch {self._cfg.get('feature_epoch', 0)}).",
                "SSVP WSL: missing .pt",
            )

        distro = str(self._cfg.get("wsl_distro", "Ubuntu"))
        py = str(self._cfg.get("wsl_python", "/home/capstone/miniconda3/envs/ssvp_feat_cpu/bin/python"))
        ssvp = str(self._cfg.get("ssvp_root_wsl", "/mnt/d/capstone_data/third_party/ssvp_slt"))
        capstone = str(self._cfg.get("capstone_root_wsl", "/mnt/d/capstone/capstone"))
        script = f"{capstone}/pipelines/run_ssvp_g2t_one.py"
        feat_wsl = _windows_to_wsl_path(feat)
        ckpt_wsl = _windows_to_wsl_path(Path(ckpt))

        use_gpu = bool(self._cfg.get("prefer_gpu_wsl", True))
        device = "cuda" if use_gpu else "cpu"
        cmd = [
            "wsl",
            "-d",
            distro,
            "-e",
            "env",
            f"PYTHONPATH={ssvp}/translation:{ssvp}/src",
            py,
            script,
            "--feature-pt",
            feat_wsl,
            "--checkpoint",
            ckpt_wsl,
            "--ssvp-root",
            ssvp,
            "--t5",
            str(self._cfg.get("t5_name_or_path", "google/t5-v1_1-base")),
            "--feature-dim",
            str(int(self._cfg.get("feature_dim", 768))),
            "--device",
            device,
        ]
        try:
            r = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=600,
                check=False,
            )
        except Exception as exc:
            return (f"[SSVP WSL error] {exc}", "SSVP WSL: subprocess failed")

        line = ""
        for row in (r.stdout or "").splitlines():
            row = row.strip()
            if row.startswith("{") and row.endswith("}"):
                line = row
        if not line:
            tail = (r.stdout or "")[-2000:]
            return (
                f"[SSVP WSL] No JSON in stdout. Exit {r.returncode}. Log:\n{tail}",
                "SSVP WSL: bad output",
            )
        try:
            obj = json.loads(line)
            text = str(obj.get("text", "")).strip()
            ok = bool(obj.get("ok"))
            meta = "SSVP WSL: SignT5 generate" + (" ok" if ok else "")
            return (text or "(empty)", meta)
        except json.JSONDecodeError:
            return (line, "SSVP WSL: parse error")


def _windows_to_wsl_path(p: Path) -> str:
    """Best-effort D:\\foo -> /mnt/d/foo for WSL."""
    s = str(p.resolve())
    m = re.match(r"^([A-Za-z]):[/\\](.*)$", s)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return s.replace("\\", "/")


def load_ssvp_g2t_settings() -> dict[str, Any]:
    return _load_yaml(_SSVP_G2T_CFG)
