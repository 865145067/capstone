from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402


def _extract_feature(frames: np.ndarray, sample_frames: int = 8) -> np.ndarray:
    """
    frames: [T, C, H, W], float in [0,1]
    Feature design:
      - sampled-frame channel mean/std (local appearance)
      - global channel mean/std/min/max (video-level appearance)
      - motion energy from sampled frame diffs (temporal cue)
    """
    t, c, _, _ = frames.shape
    idx = np.linspace(0, t - 1, num=min(sample_frames, t), dtype=int)
    sampled = frames[idx]  # [S,C,H,W]

    # [S, C]
    sm = sampled.mean(axis=(2, 3))
    ss = sampled.std(axis=(2, 3))

    g_mean = frames.mean(axis=(0, 2, 3))  # [C]
    g_std = frames.std(axis=(0, 2, 3))  # [C]
    g_min = frames.min(axis=(0, 2, 3))  # [C]
    g_max = frames.max(axis=(0, 2, 3))  # [C]

    # Simple temporal signal from sampled frame differences
    gray = sampled.mean(axis=1)  # [S,H,W]
    if gray.shape[0] > 1:
        mdiff = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))  # [S-1]
    else:
        mdiff = np.zeros((1,), dtype=np.float32)

    feat = np.concatenate(
        [
            sm.reshape(-1),
            ss.reshape(-1),
            g_mean,
            g_std,
            g_min,
            g_max,
            np.array([mdiff.mean(), mdiff.std(), mdiff.max()], dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)
    return feat


def _build_xy(ds: WLASLDataset, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    n = len(ds)
    t0 = time.time()
    for i in range(n):
        it = ds[i]
        frames = it["frames"].cpu().numpy()  # [T,C,H,W]
        feat = _extract_feature(frames, sample_frames=sample_frames)
        xs.append(feat)
        ys.append(int(it["target"].item()))
        if (i + 1) % 100 == 0:
            print(f"[features] {i+1}/{n} extracted, elapsed={time.time()-t0:.1f}s", flush=True)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def _topk_acc(proba: np.ndarray, y_true: np.ndarray, k: int = 5) -> float:
    if proba.ndim != 2 or proba.shape[0] != len(y_true):
        return 0.0
    kk = min(max(1, int(k)), proba.shape[1])
    topk = np.argpartition(-proba, kth=kk - 1, axis=1)[:, :kk]
    hit = (topk == y_true.reshape(-1, 1)).any(axis=1)
    return float(hit.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description="WLASL ML baselines (frame features + LR/RF/XGBoost).")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=20)
    ap.add_argument("--max-train-samples", type=int, default=2000)
    ap.add_argument("--max-val-samples", type=int, default=500)
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--sample-frames", type=int, default=8)
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    run_name = args.run_name.strip() or f"wlasl_ml_top{args.top_k_classes}"
    out_dir = _ROOT / "artifacts" / "reports" / "gesture"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{run_name}_ml_report.json"
    out_csv = out_dir / f"{run_name}_ml_report.csv"

    print("[data] loading datasets...", flush=True)
    train_ds = WLASLDataset(
        data_root=args.data_root,
        split="train",
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=args.sequence_length,
        input_size=args.input_size,
        max_samples=args.max_train_samples,
        augment=False,
    )
    val_ds = WLASLDataset(
        data_root=args.data_root,
        split="val",
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=args.sequence_length,
        input_size=args.input_size,
        max_samples=args.max_val_samples,
        augment=False,
    )
    print(f"[data] train={len(train_ds)} val={len(val_ds)} classes={len(train_ds.label_to_idx)}", flush=True)

    x_train, y_train = _build_xy(train_ds, sample_frames=args.sample_frames)
    x_val, y_val = _build_xy(val_ds, sample_frames=args.sample_frames)
    print(f"[features] X_train={x_train.shape}, X_val={x_val.shape}", flush=True)

    models: dict[str, object] = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1500, n_jobs=-1)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
        "xgboost": XGBClassifier(
            n_estimators=600,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        ),
    }

    rows: list[dict[str, object]] = []
    for name, model in models.items():
        print(f"[train] {name} ...", flush=True)
        t0 = time.time()
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        top1 = float(accuracy_score(y_val, pred))
        top5 = 0.0
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(x_val)
                top5 = _topk_acc(proba, y_val, k=5)
            except Exception:
                top5 = 0.0
        sec = time.time() - t0
        row = {
            "model": name,
            "val_top1": round(top1, 6),
            "val_top5": round(top5, 6),
            "fit_eval_seconds": round(sec, 2),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "num_classes": int(len(train_ds.label_to_idx)),
            "feature_dim": int(x_train.shape[1]),
        }
        rows.append(row)
        print(f"[result] {name}: top1={top1:.4f} top5={top5:.4f} time={sec:.1f}s", flush=True)

    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "val_top1",
                "val_top5",
                "fit_eval_seconds",
                "train_samples",
                "val_samples",
                "num_classes",
                "feature_dim",
            ],
        )
        wr.writeheader()
        wr.writerows(rows)

    print(f"[done] report_json={out_json}")
    print(f"[done] report_csv={out_csv}")


if __name__ == "__main__":
    main()
