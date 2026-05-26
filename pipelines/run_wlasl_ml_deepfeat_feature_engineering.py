from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402
from pipelines.run_wlasl_ml_deepfeat import _build_backbone, _extract_video_feature  # noqa: E402


def _build_xy(ds: WLASLDataset, backbone: torch.nn.Module, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    t0 = time.time()
    for i in range(len(ds)):
        it = ds[i]
        xs.append(_extract_video_feature(it["frames"], backbone, sample_frames=sample_frames))
        ys.append(int(it["target"].item()))
        if (i + 1) % 100 == 0:
            print(f"[extract] {i+1}/{len(ds)} elapsed={time.time()-t0:.1f}s", flush=True)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _topk_acc(proba: np.ndarray, y_true: np.ndarray, k: int = 5) -> float:
    kk = min(max(1, int(k)), proba.shape[1])
    topk = np.argpartition(-proba, kth=kk - 1, axis=1)[:, :kk]
    return float((topk == y_true.reshape(-1, 1)).any(axis=1).mean())


def _eval_model(name: str, model: object, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> dict:
    t0 = time.time()
    model.fit(x_train, y_train)
    pred = model.predict(x_val)
    top1 = float(accuracy_score(y_val, pred))
    top5 = 0.0
    if hasattr(model, "predict_proba"):
        try:
            top5 = _topk_acc(model.predict_proba(x_val), y_val, k=5)
        except Exception:
            top5 = 0.0
    sec = time.time() - t0
    row = {"name": name, "top1": round(top1, 6), "top5": round(top5, 6), "seconds": round(sec, 2)}
    print(f"[result] {name}: top1={top1:.4f} top5={top5:.4f} time={sec:.1f}s", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Deep-feature + feature engineering ablation on WLASL.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=119)
    ap.add_argument("--sample-frames", type=int, default=12)
    ap.add_argument("--run-name", default="wlasl_deepfeat_fe")
    ap.add_argument("--with-mi", action="store_true", help="Enable mutual-info SelectKBest runs (slow on 1000+ samples).")
    args = ap.parse_args()

    out_dir = _ROOT / "artifacts" / "reports" / "gesture"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.run_name}.json"
    out_csv = out_dir / f"{args.run_name}.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, _ = _build_backbone(device)

    train_ds = WLASLDataset(
        data_root=args.data_root,
        split="train",
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=16,
        input_size=160,
        max_samples=5000,
        augment=False,
    )
    val_ds = WLASLDataset(
        data_root=args.data_root,
        split="val",
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=16,
        input_size=160,
        max_samples=1200,
        augment=False,
    )
    print(f"[data] train={len(train_ds)} val={len(val_ds)} classes={len(train_ds.label_to_idx)}", flush=True)

    x_train, y_train = _build_xy(train_ds, backbone, args.sample_frames)
    x_val, y_val = _build_xy(val_ds, backbone, args.sample_frames)
    print(f"[feature] x_train={x_train.shape} x_val={x_val.shape}", flush=True)

    rows: list[dict] = []

    # Baselines
    rows.append(
        _eval_model(
            "baseline_lr",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))]),
            x_train,
            y_train,
            x_val,
            y_val,
        )
    )
    rows.append(
        _eval_model(
            "baseline_rf",
            RandomForestClassifier(
                n_estimators=1200, random_state=42, n_jobs=-1, class_weight="balanced_subsample", max_features="sqrt"
            ),
            x_train,
            y_train,
            x_val,
            y_val,
        )
    )
    rows.append(
        _eval_model(
            "baseline_xgb",
            XGBClassifier(
                n_estimators=800,
                max_depth=8,
                learning_rate=0.03,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="multi:softprob",
                eval_metric="mlogloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=42,
            ),
            x_train,
            y_train,
            x_val,
            y_val,
        )
    )

    # Feature engineering: variance threshold + mutual info selection (optional, very slow)
    if args.with_mi:
        for k in (256, 512, 768):
            rows.append(
                _eval_model(
                    f"mi{k}_lr",
                    Pipeline(
                        [
                            ("var", VarianceThreshold(1e-8)),
                            ("mi", SelectKBest(mutual_info_classif, k=min(k, x_train.shape[1]))),
                            ("scaler", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=5000)),
                        ]
                    ),
                    x_train,
                    y_train,
                    x_val,
                    y_val,
                )
            )
            rows.append(
                _eval_model(
                    f"mi{k}_xgb",
                    Pipeline(
                        [
                            ("var", VarianceThreshold(1e-8)),
                            ("mi", SelectKBest(mutual_info_classif, k=min(k, x_train.shape[1]))),
                            (
                                "clf",
                                XGBClassifier(
                                    n_estimators=900,
                                    max_depth=8,
                                    learning_rate=0.03,
                                    subsample=0.95,
                                    colsample_bytree=0.95,
                                    objective="multi:softprob",
                                    eval_metric="mlogloss",
                                    tree_method="hist",
                                    n_jobs=-1,
                                    random_state=42,
                                ),
                            ),
                        ]
                    ),
                    x_train,
                    y_train,
                    x_val,
                    y_val,
                )
            )

    # Feature engineering: L1-based selection
    rows.append(
        _eval_model(
            "l1select_lr",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "l1sel",
                        SelectFromModel(LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=3000)),
                    ),
                    ("clf", LogisticRegression(max_iter=5000)),
                ]
            ),
            x_train,
            y_train,
            x_val,
            y_val,
        )
    )

    # Feature engineering: PCA
    for n_comp in (128, 256, 512):
        rows.append(
            _eval_model(
                f"pca{n_comp}_lr",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=min(n_comp, x_train.shape[1]), random_state=42)),
                        ("clf", LogisticRegression(max_iter=5000)),
                    ]
                ),
                x_train,
                y_train,
                x_val,
                y_val,
            )
        )

    rows_sorted = sorted(rows, key=lambda r: float(r["top1"]), reverse=True)
    out_json.write_text(json.dumps(rows_sorted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["name", "top1", "top5", "seconds"])
        wr.writeheader()
        wr.writerows(rows_sorted)
    print(f"[done] {out_json}")
    print(f"[done] {out_csv}")
    print("[best]", rows_sorted[0] if rows_sorted else {})


if __name__ == "__main__":
    main()
