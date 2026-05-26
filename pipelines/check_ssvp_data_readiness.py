from __future__ import annotations

import argparse
import json
from pathlib import Path


def _count_mp4(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for _ in root.rglob("*.mp4"))


def _check_manifest(path: Path) -> dict:
    if not path.is_file():
        return {"exists": False, "rows": 0, "header_ok": False}
    rows = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if not rows:
        return {"exists": True, "rows": 0, "header_ok": False}
    header_ok = rows[0].strip() == "video_name\tduration\tcaption"
    return {"exists": True, "rows": max(0, len(rows) - 1), "header_ok": header_ok}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("D:/capstone_data/how2sign"))
    ap.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/reports/ssvp_data_readiness.json"),
    )
    args = ap.parse_args()

    data_root = args.data_root
    manifests = data_root / "manifests"
    videos = data_root / "videos"

    train = _check_manifest(manifests / "train.tsv")
    val = _check_manifest(manifests / "val.tsv")
    test = _check_manifest(manifests / "test.tsv")
    mp4_count = _count_mp4(videos)

    checks = {
        "data_root_exists": data_root.is_dir(),
        "manifests_dir_exists": manifests.is_dir(),
        "videos_dir_exists": videos.is_dir(),
        "mp4_count": mp4_count,
        "train_tsv": train,
        "val_tsv": val,
        "test_tsv": test,
    }

    # Minimal readiness rule for feature extraction:
    # - manifests + videos exist
    # - at least one split manifest has rows and expected header
    # - at least one video exists
    has_manifest_rows = any(
        x["exists"] and x["header_ok"] and x["rows"] > 0 for x in (train, val, test)
    )
    ready = (
        checks["manifests_dir_exists"]
        and checks["videos_dir_exists"]
        and has_manifest_rows
        and mp4_count > 0
    )

    result = {
        "ready_for_feature_extraction": bool(ready),
        "data_root": str(data_root),
        "checks": checks,
        "next_action": (
            "Run How2Sign full-video segmentation (frontal RGB + re-aligned timestamps) and regenerate manifests."
            if not ready
            else "Ready for translation/launch_feature_extraction.py"
        ),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote: {args.output_json}")
    print(f"[status] ready_for_feature_extraction={result['ready_for_feature_extraction']}")
    print(f"[videos] mp4_count={mp4_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

