from __future__ import annotations

from pathlib import Path

import numpy as np


def render_pose_sequence(sequence, output_path: str) -> str:
    """
    Render a pose sequence to a small MP4 (visual sanity check for text→pose).

    Expects `sequence` as list/array of shape [T, D] (D>=2 uses first two dims as 2D motion).
    If empty, writes a short placeholder clip.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required for pose rendering.") from exc

    seq = np.asarray(sequence, dtype=np.float32)
    if seq.size == 0:
        seq = np.zeros((60, 75), dtype=np.float32)
        seq[:, 0] = np.sin(np.linspace(0, 4 * np.pi, 60))
        seq[:, 1] = np.cos(np.linspace(0, 4 * np.pi, 60))

    if seq.ndim != 2:
        seq = seq.reshape(-1, seq.shape[-1])

    t_steps, dim = seq.shape
    t_steps = min(int(t_steps), 300)
    h, w = 240, 320
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, 12.0, (w, h))

    for t in range(t_steps):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x = float(seq[t, 0]) if dim > 0 else 0.0
        y = float(seq[t, 1]) if dim > 1 else 0.0
        px = int(np.clip(w / 2 + x * 25.0, 4, w - 5))
        py = int(np.clip(h / 2 + y * 25.0, 4, h - 5))
        cv2.circle(frame, (px, py), 10, (80, 200, 255), -1)
        cv2.putText(
            frame,
            "text->pose preview",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()
    if not out.is_file() or out.stat().st_size == 0:
        out.write_bytes(b"")
    return str(out)
