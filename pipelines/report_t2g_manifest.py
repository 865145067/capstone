"""
Report text→gesture retrieval coverage: manifest row count + how many rows resolve to an existing mp4.

  cd D:/capstone/capstone
  python pipelines/report_t2g_manifest.py
  python pipelines/report_t2g_manifest.py --manifest D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/manifests/train.tsv --videos-root D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/videos
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from services.t2g_retrieval_service import T2GRetrievalIndex, _resolve_video  # noqa: PLC0415
from utils.t2g_paths import get_t2g_retrieval_paths  # noqa: PLC0415


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--videos-root", type=Path, default=None)
    ap.add_argument("--max-check", type=int, default=0, help="If >0, only verify first N rows (faster for huge manifests)")
    args = ap.parse_args()

    m, v = get_t2g_retrieval_paths()
    manifest = args.manifest or m
    vroot = args.videos_root or v

    print(f"manifest:  {manifest}")
    print(f"videos:    {vroot}")
    if not manifest.is_file():
        print("ERROR: manifest not found.")
        raise SystemExit(1)
    if not vroot.is_dir():
        print("ERROR: videos root not found.")
        raise SystemExit(1)

    idx = T2GRetrievalIndex(manifest, vroot)
    idx.load()
    n = len(idx._rows)
    ok = 0
    limit = int(args.max_check) if args.max_check and args.max_check > 0 else n
    for i, (video_name, _cap, abs_path) in enumerate(idx._rows):
        if i >= limit:
            break
        if abs_path is not None and abs_path.is_file():
            ok += 1
            continue
        vp = _resolve_video(vroot, video_name)
        if vp.is_file():
            ok += 1
    checked = min(limit, n)
    print(f"rows in manifest:     {n}")
    print(f"rows checked:         {checked}")
    print(f"existing video files: {ok} / {checked}")
    if checked < n:
        print("(use --max-check 0 to scan all; may take time on ~40k rows)")


if __name__ == "__main__":
    main()
