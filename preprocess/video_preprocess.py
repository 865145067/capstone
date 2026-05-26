from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


def _sample_indices(total: int, target: int) -> np.ndarray:
    if total <= 0:
        return np.zeros((target,), dtype=np.int32)
    if total >= target:
        return np.linspace(0, total - 1, num=target, dtype=np.int32)
    # Repeat last frame when video is shorter than target length.
    base = np.arange(total, dtype=np.int32)
    pad = np.full((target - total,), total - 1, dtype=np.int32)
    return np.concatenate([base, pad], axis=0)


def read_video_tensor(
    path: str,
    sequence_length: int = 32,
    input_size: int = 224,
    bbox: tuple[int, int, int, int] | None = None,
) -> torch.Tensor:
    """
    Decode video with OpenCV and return float tensor [T, C, H, W] in [0,1].
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Gesture video not found: {p}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {p}")

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from video: {p}")

    idx = _sample_indices(len(frames), int(sequence_length))
    sampled: list[np.ndarray] = []
    for i in idx:
        fr = frames[int(i)]
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            h, w = fr.shape[:2]
            x1 = max(0, min(int(x1), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            x2 = max(1, min(int(x2), w))
            y2 = max(1, min(int(y2), h))
            if x2 > x1 and y2 > y1:
                fr = fr[y1:y2, x1:x2]
        fr = cv2.resize(fr, (int(input_size), int(input_size)), interpolation=cv2.INTER_AREA)
        sampled.append(fr)

    arr = np.stack(sampled, axis=0).astype(np.float32) / 255.0  # [T,H,W,C]
    arr = np.transpose(arr, (0, 3, 1, 2))  # [T,C,H,W]
    return torch.from_numpy(arr)


def preprocess_video(path: str, sequence_length: int = 32, input_size: int = 224) -> dict[str, Any]:
    """
    Minimal preprocessing payload for gesture inference.

    Minimal inference payload with decoded frame tensor.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Gesture video not found: {p}")
    frames = read_video_tensor(str(p), sequence_length=int(sequence_length), input_size=int(input_size))
    return {
        "path": str(p),
        "video_id": p.stem,
        "sequence_length": int(sequence_length),
        "input_size": int(input_size),
        "frames": frames,
    }
