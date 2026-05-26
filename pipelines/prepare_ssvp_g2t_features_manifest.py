"""
Build `*_features.tsv` manifests for upstream SSVP translation (SignFeaturesDataset).

Reads a DailyMoth-style manifest (video_name, duration, caption), loads each `.pt`
under `features_root / epoch / prefix / stem.pt`, and writes tab-separated rows:
`video_name<TAB>length<TAB>caption`.

Example:
  python pipelines/prepare_ssvp_g2t_features_manifest.py \\
    --manifest D:/capstone_data/dm70_demo_200/manifests/train.tsv \\
    --features-root D:/capstone_data/ssvp_features_dm70_demo_200 \\
    --epoch 0 \\
    --output D:/capstone_data/ssvp_g2t_pack_demo200/manifests/train_features.tsv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--features-root", type=Path, required=True)
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    lines = args.manifest.read_text(encoding="utf-8", errors="ignore").splitlines()
    if not lines:
        raise SystemExit("empty manifest")

    out_rows: list[str] = []
    missing = 0
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        name = parts[0].strip()
        cap = parts[2].strip()
        stem = Path(name).stem
        prefix = stem[:5]
        fp = args.features_root / str(args.epoch) / prefix / f"{stem}.pt"
        if not fp.is_file():
            missing += 1
            continue
        feats = torch.load(fp, map_location="cpu")
        length = int(feats.shape[0]) if isinstance(feats, torch.Tensor) and feats.dim() == 2 else 1
        out_rows.append(f"{name}\t{length}\t{cap}\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # No header row — matches SSVP SignFeaturesDataset expectations.
    args.output.write_text("".join(out_rows), encoding="utf-8")
    print(f"[ok] wrote {len(out_rows)} rows -> {args.output} (skipped missing files: {missing})")
    return 0 if out_rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
