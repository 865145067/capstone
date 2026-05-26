from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_manifest_video_ids(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    ids: list[str] = []
    for line in lines:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        if parts[0] == "video_name":
            continue
        try:
            float(parts[1])
        except Exception:
            # Match SSVP dataset behavior: rows with invalid duration are skipped.
            continue
        video_name = Path(parts[0]).stem
        if video_name:
            ids.append(video_name)
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--max-missing-show", type=int, default=200)
    ap.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/reports/ssvp_feature_verify.json"),
    )
    args = ap.parse_args()

    manifest = args.data_dir / "manifests" / f"{args.split}.tsv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")

    expected_ids = _read_manifest_video_ids(manifest)
    epoch_root = args.output_dir / str(args.epoch)

    missing = []
    found = 0
    for vid in expected_ids:
        prefix = vid[:5]
        fp = epoch_root / prefix / f"{vid}.pt"
        if fp.is_file():
            found += 1
        else:
            missing.append(vid)

    total = len(expected_ids)
    coverage = (found / total) if total > 0 else 0.0
    ok = (total > 0) and (len(missing) == 0)

    report = {
        "ok": ok,
        "split": args.split,
        "epoch": args.epoch,
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "manifest": str(manifest),
        "expected_count": total,
        "found_count": found,
        "missing_count": len(missing),
        "coverage_rate": coverage,
        "missing_preview": missing[: max(0, int(args.max_missing_show))],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote: {args.output_json}")
    print(f"[status] ok={ok} coverage={coverage:.2%} found={found}/{total}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

