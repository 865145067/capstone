from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402
from pipelines.run_wlasl_ml_baselines import _extract_feature  # noqa: E402


def _build_xy(ds: WLASLDataset, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for i in range(len(ds)):
        it = ds[i]
        fr = it["frames"].cpu().numpy()
        xs.append(_extract_feature(fr, sample_frames=sample_frames))
        ys.append(int(it["target"].item()))
    return np.stack(xs), np.array(ys)


def main() -> None:
    ap = argparse.ArgumentParser(description="Grid-search RF/XGB on WLASL frame-feature baseline.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--sample-frames", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--max-train-samples", type=int, default=3000)
    ap.add_argument("--max-val-samples", type=int, default=800)
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--run-name", default="wlasl_ml_search")
    args = ap.parse_args()

    all_rows: list[dict] = []
    for topk in args.top_k_classes:
        train_ds = WLASLDataset(
            data_root=args.data_root,
            split="train",
            top_k=topk,
            return_frames=True,
            sequence_length=args.sequence_length,
            input_size=args.input_size,
            max_samples=args.max_train_samples,
            augment=False,
        )
        val_ds = WLASLDataset(
            data_root=args.data_root,
            split="val",
            top_k=topk,
            return_frames=True,
            sequence_length=args.sequence_length,
            input_size=args.input_size,
            max_samples=args.max_val_samples,
            augment=False,
        )
        print(f"[data] topk={topk} train={len(train_ds)} val={len(val_ds)}", flush=True)
        for sf in args.sample_frames:
            xtr, ytr = _build_xy(train_ds, sf)
            xva, yva = _build_xy(val_ds, sf)
            print(f"[feat] topk={topk} sample_frames={sf} Xtr={xtr.shape} Xva={xva.shape}", flush=True)

            for rs in [1, 7, 13, 21, 42, 77, 99]:
                for ne in [300, 600, 1000]:
                    rf = RandomForestClassifier(
                        n_estimators=ne,
                        random_state=rs,
                        n_jobs=-1,
                        class_weight="balanced_subsample",
                        max_features="sqrt",
                    )
                    rf.fit(xtr, ytr)
                    p = rf.predict(xva)
                    acc = float(accuracy_score(yva, p))
                    all_rows.append(
                        {
                            "model": "rf",
                            "topk": topk,
                            "sample_frames": sf,
                            "seed": rs,
                            "n_estimators": ne,
                            "acc_top1": acc,
                            "n_train": int(len(ytr)),
                            "n_val": int(len(yva)),
                        }
                    )

            is_binary = int(len(np.unique(ytr))) <= 2
            for rs in [1, 42, 99]:
                for md in [4, 6, 8]:
                    xgb = XGBClassifier(
                        n_estimators=400,
                        max_depth=md,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="binary:logistic" if is_binary else "multi:softprob",
                        eval_metric="mlogloss",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=rs,
                    )
                    xgb.fit(xtr, ytr)
                    p = xgb.predict(xva)
                    acc = float(accuracy_score(yva, p))
                    all_rows.append(
                        {
                            "model": "xgb",
                            "topk": topk,
                            "sample_frames": sf,
                            "seed": rs,
                            "max_depth": md,
                            "acc_top1": acc,
                            "n_train": int(len(ytr)),
                            "n_val": int(len(yva)),
                        }
                    )

    all_rows.sort(key=lambda x: x["acc_top1"], reverse=True)
    out = _ROOT / "artifacts" / "reports" / "gesture" / f"{args.run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[best10]")
    for r in all_rows[:10]:
        print(r)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
