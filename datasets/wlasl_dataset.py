from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import cv2
import yaml
import torch

from preprocess.video_preprocess import read_video_tensor


class WLASLDataset:
    """
    Minimal WLASL dataset reader for Phase 1 training/inference wiring.

    Expected local layout (current project default):
      D:/capstone_data/wlasl/
        - wlasl_repo/start_kit/WLASL_v0.3.json
        - huggingface/data/**/<video_id>.mp4   (HF snapshot Voxel51/WLASL; subset of JSON)
        - extra_videos/<video_id>.mp4          (optional; fills IDs not on HF)
    """

    def __init__(
        self,
        data_root: str | Path | None = None,
        split: str = "train",
        top_k: int | None = None,
        return_frames: bool = False,
        sequence_length: int = 32,
        input_size: int = 224,
        max_samples: int | None = None,
        augment: bool = False,
    ) -> None:
        self.data_root = Path(data_root) if data_root else self._default_data_root()
        self.split = split
        self.top_k = top_k
        self.return_frames = return_frames
        self.sequence_length = int(sequence_length)
        self.input_size = int(input_size)
        self.max_samples = max_samples
        self.augment = augment

        self._media_root = self._wlasl_media_root()
        self._json_path = self._resolve_json_path()
        self._video_root = self._media_root / "huggingface" / "data"
        self._extra_video_root = self._media_root / "extra_videos"

        self.label_to_idx: dict[str, int] = {}
        self.idx_to_label: dict[int, str] = {}
        self.samples: list[dict[str, Any]] = []

        self._load()

    def _wlasl_media_root(self) -> Path:
        """Directory containing ``huggingface/data`` and ``extra_videos`` (WLASL layout)."""
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "gesture_config.yaml"
        if cfg_path.is_file():
            with open(cfg_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            w = cfg.get("wlasl_data_root")
            if w and str(w).strip():
                p = Path(str(w).strip())
                if p.is_dir():
                    return p
        return self.data_root

    def _resolve_json_path(self) -> Path:
        """Prefer ``WLASL_JSON`` env, then ``wlasl_json`` in gesture_config, else default."""
        env = os.environ.get("WLASL_JSON", "").strip()
        if env:
            p = Path(env)
            if p.is_file():
                return p
        default = self.data_root / "wlasl_repo" / "start_kit" / "WLASL_v0.3.json"
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "gesture_config.yaml"
        if not cfg_path.is_file():
            return default
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        rel = cfg.get("wlasl_json")
        if rel and str(rel).strip():
            rel_s = str(rel).strip()
            wroot = cfg.get("wlasl_data_root")
            if wroot and str(wroot).strip():
                cand = Path(str(wroot).strip()) / rel_s
                if cand.is_file():
                    return cand
            cand = self.data_root / rel_s
            if cand.is_file():
                return cand
        return default

    @staticmethod
    def _is_video_readable(path: Path) -> bool:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return False
        ok, _ = cap.read()
        cap.release()
        return bool(ok)

    def _default_data_root(self) -> Path:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "gesture_config.yaml"
        if cfg_path.is_file():
            with open(cfg_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            raw = cfg.get("data_root")
            if raw:
                return Path(str(raw))
        return Path("D:/capstone_data/wlasl")

    def _load(self) -> None:
        if not self._json_path.is_file():
            raise FileNotFoundError(f"WLASL metadata not found: {self._json_path}")
        if not self._video_root.is_dir():
            raise FileNotFoundError(f"WLASL video root not found: {self._video_root}")
        # extra_videos is optional; created by pipelines/download_wlasl_missing.py

        with open(self._json_path, encoding="utf-8") as f:
            classes = json.load(f)

        if self.top_k is not None:
            classes = classes[: int(self.top_k)]

        video_path_map = self._build_video_path_map()
        filtered: list[dict[str, Any]] = []

        labels = [c["gloss"] for c in classes]
        self.label_to_idx = {label: i for i, label in enumerate(labels)}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}

        for c in classes:
            label = c["gloss"]
            target = self.label_to_idx[label]
            for inst in c.get("instances", []):
                if self.split and inst.get("split") != self.split:
                    continue
                video_id = str(inst.get("video_id", "")).strip()
                if not video_id:
                    continue
                video_path = video_path_map.get(video_id)
                if video_path is None:
                    continue
                if not self._is_video_readable(video_path):
                    continue
                filtered.append(
                    {
                        "video_id": video_id,
                        "label": label,
                        "target": target,
                        "video_path": str(video_path),
                        "meta": inst,
                    }
                )

        if self.max_samples is not None:
            filtered = filtered[: int(self.max_samples)]
        self.samples = filtered

    def _build_video_path_map(self) -> dict[str, Path]:
        path_map: dict[str, Path] = {}
        for root in (self._video_root, self._extra_video_root):
            if not root.is_dir():
                continue
            for p in root.rglob("*.mp4"):
                path_map.setdefault(p.stem, p)
        return path_map

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.samples[index]
        if not self.return_frames:
            return item
        frames = read_video_tensor(
            item["video_path"],
            sequence_length=self.sequence_length,
            input_size=self.input_size,
            bbox=tuple(item["meta"].get("bbox", [])) if isinstance(item.get("meta"), dict) and item["meta"].get("bbox") else None,
        )
        if self.augment and self.split == "train":
            # Random horizontal flip
            if random.random() < 0.5:
                frames = torch.flip(frames, dims=[3])  # [T,C,H,W], flip W
            # Mild brightness jitter
            if random.random() < 0.5:
                scale = 0.9 + 0.2 * random.random()  # [0.9,1.1]
                frames = torch.clamp(frames * scale, 0.0, 1.0)
        return {
            "frames": frames,  # [T,C,H,W]
            "target": torch.tensor(int(item["target"]), dtype=torch.long),
            "label": item["label"],
            "video_path": item["video_path"],
            "video_id": item["video_id"],
        }
