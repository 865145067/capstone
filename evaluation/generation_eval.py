from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.generation.text_to_pose import TextToPoseModel


def evaluate_generation(checkpoint_path: str, val_jsonl: str, max_samples: int = 200) -> dict:
    model = TextToPoseModel(checkpoint_path=checkpoint_path, device="cpu")
    rows = []
    with open(val_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) >= max_samples:
                break
    if not rows:
        return {"samples": 0, "mse": float("inf")}

    mse_values: list[float] = []
    for r in rows:
        text = str(r.get("text", ""))
        gt = np.asarray(r.get("poses", []), dtype=np.float32)
        pred = np.asarray(model.generate(text).get("poses", []), dtype=np.float32)
        if gt.size == 0 or pred.size == 0:
            continue
        n = min(gt.shape[0], pred.shape[0])
        d = min(gt.shape[1], pred.shape[1]) if gt.ndim == 2 and pred.ndim == 2 else 0
        if n <= 0 or d <= 0:
            continue
        mse_values.append(float(np.mean((gt[:n, :d] - pred[:n, :d]) ** 2)))
    mean_mse = float(np.mean(mse_values)) if mse_values else float("inf")
    return {"samples": len(mse_values), "mse": mean_mse}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--val-jsonl", type=str, required=True)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--save-json", type=str, default="")
    args = parser.parse_args()
    out = evaluate_generation(args.checkpoint_path, args.val_jsonl, max_samples=args.max_samples)
    print(out)
    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=True, indent=2)
        print(f"saved generation eval json: {p}")


if __name__ == "__main__":
    main()
