from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet18_Weights, resnet18
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402


def _build_backbone(device: torch.device) -> tuple[nn.Module, int]:
    try:
        m = resnet18(weights=ResNet18_Weights.DEFAULT)
    except Exception:
        m = resnet18(weights=None)
    feat_dim = int(m.fc.in_features)
    m.fc = nn.Identity()
    m.eval().to(device)
    return m, feat_dim


@torch.no_grad()
def _extract_video_feature(frames: torch.Tensor, backbone: nn.Module, *, sample_frames: int) -> np.ndarray:
    # frames: [T,C,H,W], float [0,1]
    t = int(frames.shape[0])
    idx = torch.linspace(0, max(0, t - 1), steps=min(sample_frames, t)).long()
    x = frames[idx].to(next(backbone.parameters()).device)  # [S,C,H,W]
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x = (x - mean) / torch.clamp(std, min=1e-6)
    f = backbone(x)  # [S,D]
    if isinstance(f, (tuple, list)):
        f = f[0]
    f = torch.flatten(f, 1)  # [S,D]
    mean = f.mean(0)
    std = f.std(0)
    mx = f.max(0).values
    return torch.cat([mean, std, mx], dim=0).cpu().numpy().astype(np.float32)


def _build_xy(ds: WLASLDataset, backbone: nn.Module, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    t0 = time.time()
    for i in range(len(ds)):
        it = ds[i]
        feat = _extract_video_feature(it["frames"], backbone, sample_frames=sample_frames)
        xs.append(feat)
        ys.append(int(it["target"].item()))
        if (i + 1) % 50 == 0:
            print(f"[deepfeat] {i+1}/{len(ds)} extracted, elapsed={time.time()-t0:.1f}s", flush=True)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _topk_acc(proba: np.ndarray, y_true: np.ndarray, k: int = 5) -> float:
    kk = min(max(1, int(k)), proba.shape[1])
    topk = np.argpartition(-proba, kth=kk - 1, axis=1)[:, :kk]
    return float((topk == y_true.reshape(-1, 1)).any(axis=1).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description="WLASL deep-feature ML baselines (ResNet18 embeddings + LR/RF/XGB).")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=3)
    ap.add_argument("--max-train-samples", type=int, default=3000)
    ap.add_argument("--max-val-samples", type=int, default=800)
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--sample-frames", type=int, default=8)
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    run_name = args.run_name.strip() or f"wlasl{args.top_k_classes}_ml_deepfeat"
    out_dir = _ROOT / "artifacts" / "reports" / "gesture"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{run_name}_report.json"
    out_csv = out_dir / f"{run_name}_report.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, feat_dim = _build_backbone(device)
    print(f"[model] resnet18 feature_dim={feat_dim}, device={device}", flush=True)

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

    x_train, y_train = _build_xy(train_ds, backbone, args.sample_frames)
    x_val, y_val = _build_xy(val_ds, backbone, args.sample_frames)
    print(f"[deepfeat] X_train={x_train.shape}, X_val={x_val.shape}", flush=True)

    models: dict[str, object] = {
        "logistic_regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))]),
        "random_forest": RandomForestClassifier(
            n_estimators=1200,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
        ),
        "xgboost": XGBClassifier(
            n_estimators=800,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic" if len(np.unique(y_train)) <= 2 else "multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        ),
    }

    rows: list[dict[str, object]] = []
    for name, model in models.items():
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
        row = {
            "model": name,
            "val_top1": round(top1, 6),
            "val_top5": round(top5, 6),
            "fit_eval_seconds": round(time.time() - t0, 2),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "num_classes": int(len(train_ds.label_to_idx)),
            "feature_dim": int(x_train.shape[1]),
            "sample_frames": int(args.sample_frames),
        }
        rows.append(row)
        print(f"[result] {name}: top1={top1:.4f} top5={top5:.4f}", flush=True)

    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[done] {out_json}")
    print(f"[done] {out_csv}")


if __name__ == "__main__":
    main()
