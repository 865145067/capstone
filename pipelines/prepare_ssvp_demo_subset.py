"""
Build a small SSVP-style data root (manifest + videos) for deadline demos.

Copies the first N valid rows from an existing train/val/test TSV into a new manifests/
folder and documents that you should junction/symlink `videos` to the full dataset.

Example (PowerShell, after this script runs):
  New-Item -ItemType Junction -Path "D:/capstone_data/dm70_demo_500/videos" `
    -Target "D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/videos"
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _valid_body_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("video_name\t"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        try:
            float(parts[1])
        except ValueError:
            continue
        out.append(line)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src-manifest",
        type=Path,
        default=Path("D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/manifests/train.tsv"),
    )
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=500)
    ap.add_argument("--split-name", type=str, default="train")
    args = ap.parse_args()

    if not args.src_manifest.is_file():
        raise FileNotFoundError(args.src_manifest)

    raw = args.src_manifest.read_text(encoding="utf-8", errors="ignore").splitlines()
    body = _valid_body_lines(raw)[: int(args.max_rows)]

    out_manifests = args.out_root / "manifests"
    out_manifests.mkdir(parents=True, exist_ok=True)
    out_tsv = out_manifests / f"{args.split_name}.tsv"
    out_tsv.write_text(
        "video_name\tduration\tcaption\n" + "\n".join(body) + "\n",
        encoding="utf-8",
    )

    readme = args.out_root / "README_DEMO_SUBSET.txt"
    readme.write_text(
        "SSVP demo subset\n"
        "================\n"
        f"Rows in {args.split_name}.tsv (excluding header): {len(body)}\n\n"
        "Link videos directory to the full blurred_clips videos folder:\n"
        "  Windows (PowerShell, run as admin if needed):\n"
        '    New-Item -ItemType Junction -Path "THIS_FOLDER/videos" `\n'
        '      -Target "D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/videos"\n'
        "  WSL:\n"
        "    ln -s /mnt/d/capstone_data/dailymoth/dailymoth-70h/blurred_clips/videos "
        "THIS_FOLDER/videos\n\n"
        "Then run feature extraction on --data-dir pointing to THIS_FOLDER.\n",
        encoding="utf-8",
    )
    print(f"[ok] wrote {out_tsv} ({len(body)} rows)")
    print(f"[ok] wrote {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
