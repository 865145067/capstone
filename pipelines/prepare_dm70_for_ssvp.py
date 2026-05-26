from __future__ import annotations

import argparse
from pathlib import Path


def _convert_manifest(src: Path, dst: Path) -> int:
    rows = src.read_text(encoding="utf-8", errors="ignore").splitlines()
    kept: list[str] = []
    for ln in rows:
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        video_name = parts[0].strip()
        duration = parts[1].strip()
        caption = "\t".join(parts[2:]).strip()
        if not video_name or not duration:
            continue
        kept.append(f"{video_name}\t{duration}\t{caption}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("video_name\tduration\tcaption\n" + "\n".join(kept) + "\n", encoding="utf-8")
    return len(kept)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm70-root", type=Path, default=Path("D:/capstone_data/dailymoth/dailymoth-70h"))
    ap.add_argument("--out-root", type=Path, default=Path("D:/capstone_data/dailymoth_ssvp"))
    args = ap.parse_args()

    manifests_in = args.dm70_root / "manifests"
    if not manifests_in.is_dir():
        raise FileNotFoundError(f"Missing DM70 manifests dir: {manifests_in}")

    out_manifests = args.out_root / "manifests"
    out_videos = args.out_root / "videos"
    out_manifests.mkdir(parents=True, exist_ok=True)
    out_videos.mkdir(parents=True, exist_ok=True)

    stats = {}
    for split in ("train", "val", "test"):
        src = manifests_in / f"{split}.tsv"
        if not src.is_file():
            stats[split] = 0
            continue
        n = _convert_manifest(src, out_manifests / f"{split}.tsv")
        stats[split] = n

    # Guidance only; actual videos can come from blurred_clips or unblurred_clips.
    hint = args.out_root / "VIDEO_SOURCE_HINT.txt"
    hint.write_text(
        "Point videos/ to one of DM70 clip dirs:\n"
        "- D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips\n"
        "- D:/capstone_data/dailymoth/dailymoth-70h/unblurred_clips\n"
        "For SSVP training, ensure file names in manifests match actual clip names.\n",
        encoding="utf-8",
    )

    print(f"[ok] prepared manifests at: {out_manifests}")
    print(f"[rows] train={stats.get('train',0)} val={stats.get('val',0)} test={stats.get('test',0)}")
    print(f"[note] {hint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

