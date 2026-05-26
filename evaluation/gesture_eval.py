from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset
from services.gesture_service import GestureService


def evaluate_gesture(
    split: str = "val",
    max_samples: int = 200,
    top_k: int = 5,
    top_k_classes: int = 100,
    checkpoint_path: str | None = None,
    model_name: str = "cnn_lstm",
) -> dict:
    ds = WLASLDataset(split=split, max_samples=max_samples, top_k=top_k_classes)
    service = GestureService(
        checkpoint_path=checkpoint_path,
        model_name=model_name,
        inference_mode="model",
    )

    total = len(ds)
    if total == 0:
        return {"split": split, "samples": 0, "top1_acc": 0.0, "topk_acc": 0.0, "k": top_k}

    top1 = 0
    topk = 0
    per_class_total: dict[str, int] = {}
    per_class_correct: dict[str, int] = {}
    labels = sorted(ds.label_to_idx.keys())
    confusion: dict[str, dict[str, int]] = {gt: {} for gt in labels}
    for item in ds.samples:
        gt = item["label"]
        pred, cands = service.recognize_with_top_k(item["video_path"], top_k=top_k)
        per_class_total[gt] = per_class_total.get(gt, 0) + 1
        confusion.setdefault(gt, {})
        confusion[gt][pred] = confusion[gt].get(pred, 0) + 1
        if pred == gt:
            top1 += 1
            per_class_correct[gt] = per_class_correct.get(gt, 0) + 1
        if gt in cands:
            topk += 1

    per_class_acc = {
        k: (per_class_correct.get(k, 0) / v if v > 0 else 0.0)
        for k, v in sorted(per_class_total.items(), key=lambda x: x[0])
    }

    return {
        "split": split,
        "samples": total,
        "top1_acc": top1 / total,
        "topk_acc": topk / total,
        "k": int(top_k),
        "top_k_classes": int(top_k_classes),
        "checkpoint_path": checkpoint_path,
        "model_name": model_name,
        "per_class_accuracy": per_class_acc,
        "confusion_counts": confusion,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--top-k-classes", type=int, default=100)
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--model-name", type=str, default="cnn_lstm")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--save-confusion-csv", type=str, default="")
    args = parser.parse_args()

    out = evaluate_gesture(
        split=args.split,
        max_samples=args.max_samples,
        top_k=args.top_k,
        top_k_classes=args.top_k_classes,
        checkpoint_path=args.checkpoint_path,
        model_name=args.model_name,
    )
    print(out)
    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=True, indent=2)
        print(f"saved eval json: {out_path}")
    if args.save_confusion_csv:
        csv_path = Path(args.save_confusion_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        labels = sorted(out["confusion_counts"].keys())
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            # header: gt,pred,count
            f.write("gt,pred,count\n")
            for gt in labels:
                row = out["confusion_counts"].get(gt, {})
                for pred, cnt in sorted(row.items(), key=lambda x: x[0]):
                    f.write(f"{gt},{pred},{cnt}\n")
        print(f"saved confusion csv: {csv_path}")


if __name__ == "__main__":
    main()
