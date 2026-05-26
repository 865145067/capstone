"""
Regenerate minimal H.264 placeholder clips for lexicon T2G (solid color, 1s, 320x240).

Requires ffmpeg on PATH. Writes into data/t2g_clips/ next to configs/t2g_lexicon.sample.json.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_OUT = _ROOT / "data" / "t2g_clips"

# filename -> ffmpeg color (distinct hues for demo)
_CLIPS: dict[str, str] = {
    "hello.mp4": "#1a3a5c",
    "i.mp4": "#2d5a27",
    "you.mp4": "#5c2d4a",
    "thank.mp4": "#6b5a1a",
}


def main() -> int:
    _OUT.mkdir(parents=True, exist_ok=True)
    for name, color in _CLIPS.items():
        dst = _OUT / name
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=320x240:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-t",
            "1",
            str(dst),
        ]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0 or not dst.is_file():
            print(r.stdout[-2000:] if r.stdout else "")
            print(f"[error] failed: {name}", file=sys.stderr)
            return r.returncode or 1
        print(f"[ok] {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
