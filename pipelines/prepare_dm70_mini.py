from __future__ import annotations

import argparse
from pathlib import Path


def _with_header(src: Path, dst: Path, max_rows: int) -> int:
    rows = src.read_text(encoding="utf-8", errors="ignore").splitlines()
    if not rows:
        dst.write_text("video_name\tduration\tcaption\n", encoding="utf-8")
        return 0

    # Source may already have header; detect by first line prefix.
    start = 1 if rows[0].startswith("video_name\t") else 0
    body = rows[start : start + max_rows]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("video_name\tduration\tcaption\n" + "\n".join(body) + "\n", encoding="utf-8")
    return len(body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", type=Path, default=Path("D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips"))
    ap.add_argument("--out-root", type=Path, default=Path("D:/capstone_data/dm70_mini"))
    ap.add_argument("--rows-per-split", type=int, default=30)
    args = ap.parse_args()

    src_manifests = args.src_root / "manifests"
    if not src_manifests.is_dir():
        raise FileNotFoundError(f"Missing manifests: {src_manifests}")

    out_manifests = args.out_root / "manifests"
    out_videos = args.out_root / "videos"
    out_manifests.mkdir(parents=True, exist_ok=True)
    out_videos.parent.mkdir(parents=True, exist_ok=True)

    stats = {}
    for split in ("train", "val", "test"):
        stats[split] = _with_header(
            src=src_manifests / f"{split}.tsv",
            dst=out_manifests / f"{split}.tsv",
            max_rows=int(args.rows_per_split),
        )

    print(f"[ok] wrote mini manifests: {out_manifests}")
    print(f"[rows] train={stats['train']} val={stats['val']} test={stats['test']}")
    print(
        "[next] Set dm70_mini/videos as a symlink/junction to "
        "D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/videos"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

