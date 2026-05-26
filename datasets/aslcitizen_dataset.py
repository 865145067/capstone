from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import torch
import yaml

from preprocess.video_preprocess import read_video_tensor


class ASLCitizenDataset:
    """
    Minimal ASL Citizen dataset reader.

    Expected local layout:
      D:/capstone_data/asl_citizen/
        - annotations/manifest.csv
        - videos/**/<file>.mp4

    Required CSV columns:
      - video_path: path relative to data_root or absolute path
      - label: class string
      - split: train|val|test
    """

    def __init__(
        self,
        data_root: str | Path | None = None,
        split: str = "train",
        return_frames: bool = False,
        sequence_length: int = 32,
        input_size: int = 224,
        max_samples: int | None = None,
    ) -> None:
        self.data_root = Path(data_root) if data_root else self._default_data_root()
        self.split = split
        self.return_frames = return_frames
        self.sequence_length = int(sequence_length)
        self.input_size = int(input_size)
        self.max_samples = max_samples

        self._manifest = self.data_root / "annotations" / "manifest.csv"

        self.label_to_idx: dict[str, int] = {}
        self.idx_to_label: dict[int, str] = {}
        self.samples: list[dict[str, Any]] = []

        self._load()

    @staticmethod
    def _is_video_readable(path: Path) -> bool:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return False
        ok, _ = cap.read()
        cap.release()
        return bool(ok)

    @staticmethod
    def _default_data_root() -> Path:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "gesture_config.yaml"
        if cfg_path.is_file():
            with open(cfg_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            raw = cfg.get("data_root")
            if raw:
                return Path(str(raw))
        return Path("D:/capstone_data/asl_citizen")

    def _resolve_video_path(self, raw: str) -> Path:
        p = Path(raw)
        if p.is_absolute():
            return p
        return self.data_root / raw

    def _load(self) -> None:
        if not self._manifest.is_file():
            raise FileNotFoundError(
                f"ASL Citizen manifest not found: {self._manifest}. "
                "Prepare annotations/manifest.csv with columns: video_path,label,split"
            )

        rows: list[dict[str, str]] = []
        with open(self._manifest, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            required = {"video_path", "label", "split"}
            if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
                raise ValueError(
                    "manifest.csv missing required columns. Need: video_path,label,split"
                )
            for row in reader:
                if row.get("split", "").strip() != self.split:
                    continue
                rows.append(row)

        labels = sorted({r["label"].strip() for r in rows if r.get("label", "").strip()})
        self.label_to_idx = {label: i for i, label in enumerate(labels)}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}

        out: list[dict[str, Any]] = []
        for row in rows:
            label = row.get("label", "").strip()
            raw_path = row.get("video_path", "").strip()
            if not label or not raw_path:
                continue
            vpath = self._resolve_video_path(raw_path)
            if not vpath.is_file():
                continue
            if not self._is_video_readable(vpath):
                continue
            out.append(
                {
                    "video_id": vpath.stem,
                    "label": label,
                    "target": self.label_to_idx[label],
                    "video_path": str(vpath),
                    "meta": row,
                }
            )
            if self.max_samples is not None and len(out) >= int(self.max_samples):
                break

        self.samples = out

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
            bbox=None,
        )
        return {
            "frames": frames,
            "target": torch.tensor(int(item["target"]), dtype=torch.long),
            "label": item["label"],
            "video_path": item["video_path"],
            "video_id": item["video_id"],
        }
