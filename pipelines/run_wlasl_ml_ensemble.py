from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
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


def _eval_from_proba(name: str, proba: np.ndarray, y_val: np.ndarray) -> dict:
    pred = np.argmax(proba, axis=1)
    top1 = float(accuracy_score(y_val, pred))
    top5 = _topk_acc(proba, y_val, k=5)
    row = {"name": name, "top1": round(top1, 6), "top5": round(top5, 6)}
    print(f"[result] {name}: top1={top1:.4f} top5={top5:.4f}", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Ensemble (LR/RF/XGB + MLP) on WLASL deep features.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=30)
    ap.add_argument("--sample-frames", type=int, default=12)
    ap.add_argument("--run-name", default="wlasl_ml_ensemble")
    args = ap.parse_args()

    out = _ROOT / "artifacts" / "reports" / "gesture" / f"{args.run_name}.json"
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
    n_classes = int(len(np.unique(y_train)))
    print(f"[feature] x_train={x_train.shape} x_val={x_val.shape}", flush=True)

    # Base learners
    lr = Pipeline([("scaler", StandardScaler()), ("clf", __import__("sklearn.linear_model").linear_model.LogisticRegression(max_iter=6000))])
    rf = RandomForestClassifier(
        n_estimators=1200, random_state=42, n_jobs=-1, class_weight="balanced_subsample", max_features="sqrt"
    )
    xgb = XGBClassifier(
        n_estimators=900,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic" if n_classes <= 2 else "multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(512, 128),
                    activation="relu",
                    alpha=1e-4,
                    learning_rate_init=1e-3,
                    max_iter=500,
                    random_state=42,
                ),
            ),
        ]
    )

    models = {"lr": lr, "rf": rf, "xgb": xgb, "mlp": mlp}
    probs: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for name, clf in models.items():
        t0 = time.time()
        clf.fit(x_train, y_train)
        p = clf.predict_proba(x_val)
        probs[name] = p
        r = _eval_from_proba(name, p, y_val)
        r["seconds"] = round(time.time() - t0, 2)
        rows.append(r)

    # Equal soft vote
    p_eq = (probs["lr"] + probs["rf"] + probs["xgb"] + probs["mlp"]) / 4.0
    rows.append(_eval_from_proba("soft_vote_equal_4", p_eq, y_val))

    # Search simple weighted vote for 4 models
    best_vote = {"name": "soft_vote_weighted", "top1": -1.0, "top5": -1.0, "weights": None}
    grid = [0.0, 0.5, 1.0, 1.5, 2.0]
    for w_lr, w_rf, w_xgb, w_mlp in itertools.product(grid, grid, grid, grid):
        ws = np.array([w_lr, w_rf, w_xgb, w_mlp], dtype=np.float64)
        if ws.sum() <= 0:
            continue
        p = (ws[0] * probs["lr"] + ws[1] * probs["rf"] + ws[2] * probs["xgb"] + ws[3] * probs["mlp"]) / ws.sum()
        pred = np.argmax(p, axis=1)
        top1 = float(accuracy_score(y_val, pred))
        if top1 > float(best_vote["top1"]):
            best_vote = {
                "name": "soft_vote_weighted",
                "top1": round(top1, 6),
                "top5": round(_topk_acc(p, y_val, k=5), 6),
                "weights": {"lr": float(w_lr), "rf": float(w_rf), "xgb": float(w_xgb), "mlp": float(w_mlp)},
            }
    print(
        f"[result] {best_vote['name']}: top1={best_vote['top1']:.4f} top5={best_vote['top5']:.4f} weights={best_vote['weights']}",
        flush=True,
    )
    rows.append(best_vote)

    rows = sorted(rows, key=lambda r: float(r["top1"]), reverse=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[best] {rows[0] if rows else {}}")
    print(f"[report] {out}")


if __name__ == "__main__":
    main()
