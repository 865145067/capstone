from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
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
from pipelines.run_wlasl_ml_deepfeat import _build_backbone, _extract_video_feature  # noqa: E402


def _build_xy(ds: WLASLDataset, backbone: torch.nn.Module, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(len(ds)):
        it = ds[i]
        xs.append(_extract_video_feature(it["frames"], backbone, sample_frames=sample_frames))
        ys.append(int(it["target"].item()))
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _fit_proba(model: object, xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray, n_cls: int) -> np.ndarray:
    model.fit(xtr, ytr)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(xva)
        if proba.ndim == 1:
            out = np.zeros((len(proba), n_cls), dtype=np.float64)
            out[:, 1] = proba
            out[:, 0] = 1.0 - proba
            return out
        if proba.shape[1] != n_cls:
            out = np.zeros((proba.shape[0], n_cls), dtype=np.float64)
            m = min(n_cls, proba.shape[1])
            out[:, :m] = proba[:, :m]
            return out
        return proba
    pred = model.predict(xva)
    out = np.zeros((len(pred), n_cls), dtype=np.float64)
    out[np.arange(len(pred)), pred.astype(int)] = 1.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Deep-feature ML tuning to chase >=80% val top1.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=3)
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    run_name = args.run_name.strip() or f"wlasl{args.top_k_classes}_ml_deepfeat_target80"
    out = _ROOT / "artifacts" / "reports" / "gesture" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, _ = _build_backbone(device)

    train_ds = WLASLDataset(
        data_root=args.data_root,
        split="train",
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=16,
        input_size=160,
        max_samples=3000,
        augment=False,
    )
    val_ds = WLASLDataset(
        data_root=args.data_root,
        split="val",
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=16,
        input_size=160,
        max_samples=800,
        augment=False,
    )
    print(f"[data] topk={args.top_k_classes} train={len(train_ds)} val={len(val_ds)}")

    rows: list[dict] = []
    best = {"acc": -1.0}

    for sf in [8, 12, 16, 20, 24]:
        xtr, ytr = _build_xy(train_ds, backbone, sf)
        xva, yva = _build_xy(val_ds, backbone, sf)
        n_cls = int(len(np.unique(ytr)))
        print(f"[feat] sample_frames={sf}, dim={xtr.shape[1]}, classes={n_cls}")

        for seed in [1, 7, 13, 21, 42, 77, 99, 123, 2026, 4096]:
            rf = RandomForestClassifier(
                n_estimators=1500,
                max_depth=None,
                min_samples_leaf=1,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )
            p = rf.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "rf", "sf": sf, "seed": seed, "acc": acc}
            rows.append(row)
            if acc > best["acc"]:
                best = row

            lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=4000))])
            p = lr.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "lr", "sf": sf, "seed": seed, "acc": acc}
            rows.append(row)
            if acc > best["acc"]:
                best = row

            xgb = XGBClassifier(
                n_estimators=1000,
                max_depth=8,
                learning_rate=0.03,
                subsample=0.95,
                colsample_bytree=0.95,
                objective="binary:logistic" if n_cls <= 2 else "multi:softprob",
                eval_metric="mlogloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
            )
            p = xgb.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "xgb", "sf": sf, "seed": seed, "acc": acc}
            rows.append(row)
            if acc > best["acc"]:
                best = row

        # soft-voting ensembles
        for sb in [1, 11, 21, 31, 41, 51]:
            probs = np.zeros((xva.shape[0], n_cls), dtype=np.float64)
            members = []
            for rs in [sb, sb + 1, sb + 2]:
                rf = RandomForestClassifier(
                    n_estimators=1500,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=rs,
                    n_jobs=-1,
                )
                probs += _fit_proba(rf, xtr, ytr, xva, n_cls)
                members.append(f"rf{rs}")
            for md in [6, 8, 10]:
                xgb = XGBClassifier(
                    n_estimators=900,
                    max_depth=md,
                    learning_rate=0.03,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="binary:logistic" if n_cls <= 2 else "multi:softprob",
                    eval_metric="mlogloss",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=sb + md,
                )
                probs += _fit_proba(xgb, xtr, ytr, xva, n_cls)
                members.append(f"xgb{md}")
            lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
            probs += _fit_proba(lr, xtr, ytr, xva, n_cls)
            members.append("lr")

            pred = np.argmax(probs, axis=1)
            acc = float(accuracy_score(yva, pred))
            row = {"model": "soft_vote", "sf": sf, "seed_base": sb, "acc": acc, "members": members}
            rows.append(row)
            if acc > best["acc"]:
                best = row

    rows.sort(key=lambda r: float(r["acc"]), reverse=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[best]", best)
    print("[top10]")
    for r in rows[:10]:
        print(r)
    print("[report]", out)


if __name__ == "__main__":
    main()
