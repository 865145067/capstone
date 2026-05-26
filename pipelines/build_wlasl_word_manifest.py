"""
Build a T2G word-level manifest from WLASL: one TSV row per gloss (caption = gloss),
with optional 4th column = absolute path to the clip (DailyMoth-style resolution not used).

Run after WLASL videos are under ``<wlasl-root>/huggingface/data`` (and optionally ``extra_videos``).

Example:
  python -m pipelines.build_wlasl_word_manifest --out D:/capstone_data/t2g_wlasl_words/train.tsv
Then set in ``configs/generation_config.yaml``::

  t2g_word_manifest: D:/capstone_data/t2g_wlasl_words/train.tsv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _video_path_map(video_root: Path, extra_root: Path) -> dict[str, Path]:
    m: dict[str, Path] = {}
    for root in (video_root, extra_root):
        if not root.is_dir():
            continue
        for p in root.rglob("*.mp4"):
            m.setdefault(p.stem, p)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="Build WLASL word-level T2G manifest TSV.")
    ap.add_argument("--wlasl-root", default="D:/capstone_data/wlasl", help="WLASL data root")
    ap.add_argument(
        "--split",
        default="train",
        choices=("train", "val", "test"),
        help="WLASL instance split to prefer when picking one clip per gloss",
    )
    ap.add_argument(
        "--out",
        default="D:/capstone_data/t2g_wlasl_words/train.tsv",
        help="Output TSV path",
    )
    ap.add_argument(
        "--json",
        dest="json_path",
        default="",
        help="WLASL JSON (default: wlasl_repo/start_kit/WLASL_v0.3.json). Use WLASL_v0.3.on_disk.json after pruning.",
    )
    args = ap.parse_args()
    root = Path(args.wlasl_root)
    json_path = Path(args.json_path) if args.json_path else root / "wlasl_repo" / "start_kit" / "WLASL_v0.3.json"
    video_root = root / "huggingface" / "data"
    extra_root = root / "extra_videos"
    if not json_path.is_file():
        raise SystemExit(f"Missing WLASL JSON: {json_path}")
    if not video_root.is_dir():
        raise SystemExit(f"Missing video folder: {video_root}")

    vmap = _video_path_map(video_root, extra_root)
    with open(json_path, encoding="utf-8") as f:
        classes = json.load(f)

    rows: list[tuple[str, float, str, str]] = []
    split = args.split
    for c in classes:
        gloss = (c.get("gloss") or "").strip()
        if not gloss:
            continue
        caption = gloss.lower()
        picked: Path | None = None
        for inst in c.get("instances", []) or []:
            if inst.get("split") != split:
                continue
            vid = str(inst.get("video_id", "")).strip()
            if not vid:
                continue
            p = vmap.get(vid)
            if p is not None and p.is_file():
                picked = p
                break
        if picked is None:
            for inst in c.get("instances", []) or []:
                vid = str(inst.get("video_id", "")).strip()
                if not vid:
                    continue
                p = vmap.get(vid)
                if p is not None and p.is_file():
                    picked = p
                    break
        if picked is None:
            continue
        name = picked.name
        dur = 2.0
        ap_str = str(picked.resolve())
        rows.append((name, dur, caption, ap_str))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["video_name\tduration\tcaption\tabsolute_mp4_path"]
    for name, dur, cap, apath in sorted(rows, key=lambda x: x[2]):
        safe = apath.replace("\t", " ")
        lines.append(f"{name}\t{dur}\t{cap}\t{safe}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
