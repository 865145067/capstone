from __future__ import annotations

import argparse
from pathlib import Path


README_TEXT = """How2Sign layout initialized for SSVP-SLT.

This folder must contain data prepared according to:
- full videos: Green Screen RGB (frontal view)
- timestamps/translations: English Translation (manually re-aligned)

Expected minimal structure:
- manifests/train.tsv
- manifests/val.tsv
- manifests/test.tsv
- videos/<prefix>/<video_name>.mp4

Manifest header must be:
video_name\\tduration\\tcaption

Important:
- Do NOT rely on pre-segmented clips if they are not manually re-aligned.
- Use full-video segmentation + re-aligned timestamps for faithful results.
"""


def _touch_tsv(path: Path) -> None:
    if path.exists():
        return
    path.write_text("video_name\tduration\tcaption\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("D:/capstone_data/how2sign"))
    args = ap.parse_args()

    root = args.data_root
    manifests = root / "manifests"
    videos = root / "videos"
    manifests.mkdir(parents=True, exist_ok=True)
    videos.mkdir(parents=True, exist_ok=True)

    for name in ("train.tsv", "val.tsv", "test.tsv"):
        _touch_tsv(manifests / name)

    note = root / "README_SSVP_PREP.txt"
    if not note.exists():
        note.write_text(README_TEXT, encoding="utf-8")

    print(f"[ok] initialized: {root}")
    print(f"[ok] manifests: {manifests}")
    print(f"[ok] videos   : {videos}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

