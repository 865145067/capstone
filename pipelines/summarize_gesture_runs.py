from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=str, default="artifacts/reports/gesture")
    parser.add_argument("--output-csv", type=str, default="artifacts/reports/gesture/summary.csv")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for p in sorted(reports_dir.glob("*_val.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        rows.append(
            {
                "run": p.stem.replace("_val", ""),
                "model_name": str(d.get("model_name", "")),
                "split": str(d.get("split", "")),
                "samples": str(d.get("samples", "")),
                "top1_acc": f"{float(d.get('top1_acc', 0.0)):.6f}",
                "topk_acc": f"{float(d.get('topk_acc', 0.0)):.6f}",
                "k": str(d.get("k", "")),
                "top_k_classes": str(d.get("top_k_classes", "")),
                "checkpoint_path": str(d.get("checkpoint_path", "")),
            }
        )

    rows.sort(key=lambda x: float(x["top1_acc"]), reverse=True)
    fields = [
        "run",
        "model_name",
        "split",
        "samples",
        "top1_acc",
        "topk_acc",
        "k",
        "top_k_classes",
        "checkpoint_path",
    ]
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"saved summary: {output_csv} (rows={len(rows)})")


if __name__ == "__main__":
    main()
