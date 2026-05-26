"""
Merge multiple DailyMoth-style TSV manifests (video_name \\t duration \\t caption) into one file.

Use this to **expand text→gesture retrieval** by combining e.g. dm70_demo + more DailyMoth rows.
Rows with missing video files under --videos-root are skipped.

Example:
  python pipelines/merge_t2g_manifests.py \\
    --out D:/capstone_data/t2g_merged/train.tsv \\
    --videos-root D:/capstone_data/dm70_demo_200/videos \\
    D:/capstone_data/dm70_demo_200/manifests/train.tsv \\
    D:/capstone_data/other_batch/manifests/extra.tsv

Then set in configs/generation_config.yaml:
  t2g_retrieval_manifest: D:/capstone_data/t2g_merged/train.tsv
  t2g_retrieval_videos_root: D:/capstone_data/dm70_demo_200/videos
(Use a --videos-root that contains all merged clips, or merge only clips under one tree.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _header_line() -> str:
    return "video_name\tduration_sec\tcaption\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge T2G retrieval manifests (TSV).")
    ap.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input manifest TSV paths (same column layout as DailyMoth demo)",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output merged TSV path")
    ap.add_argument(
        "--videos-root",
        type=Path,
        default=None,
        help="If set, skip rows whose resolved video file is missing under this root",
    )
    ap.add_argument("--dedupe", choices=["video_name", "none"], default="video_name")
    args = ap.parse_args()

    from services.t2g_retrieval_service import _resolve_video  # noqa: PLC0415

    seen: set[str] = set()
    rows_out: list[str] = []
    for manifest in args.inputs:
        if not manifest.is_file():
            print(f"[skip] not found: {manifest}")
            continue
        lines = manifest.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            video_name = parts[0].strip()
            if args.dedupe == "video_name" and video_name in seen:
                continue
            if args.videos_root is not None:
                vp = _resolve_video(Path(args.videos_root), video_name)
                if not vp.is_file():
                    continue
            seen.add(video_name)
            rows_out.append("\t".join(parts[:3]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    body = _header_line() + "\n".join(rows_out) + ("\n" if rows_out else "")
    args.out.write_text(body, encoding="utf-8")
    print(f"Wrote {len(rows_out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
