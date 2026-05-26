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
from torch.utils.data import DataLoader
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402


def _collate(batch):
    frames = torch.stack([x["frames"] for x in batch], dim=0)  # [B,T,C,H,W]
    targets = torch.stack([x["target"] for x in batch], dim=0)  # [B]
    return frames, targets


def _build_videomae_backbone(pretrained_name: str, device: torch.device):
    from transformers import AutoImageProcessor, VideoMAEModel  # type: ignore

    model = VideoMAEModel.from_pretrained(pretrained_name)
    model.to(device).eval()
    proc = AutoImageProcessor.from_pretrained(pretrained_name)
    mean = torch.tensor(getattr(proc, "image_mean", [0.5, 0.5, 0.5]), dtype=torch.float32, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(getattr(proc, "image_std", [0.5, 0.5, 0.5]), dtype=torch.float32, device=device).view(1, 1, 3, 1, 1)
    return model, mean, std


@torch.no_grad()
def _extract_xy(loader: DataLoader, model: nn.Module, mean: torch.Tensor, std: torch.Tensor, device: torch.device):
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    t0 = time.time()
    done = 0
    total = len(loader.dataset)
    for frames, targets in loader:
        frames = frames.to(device, non_blocking=True).float()  # [B,T,C,H,W]
        frames = (frames - mean) / torch.clamp(std, min=1e-6)
        out = model(pixel_values=frames).last_hidden_state  # [B,N,D]
        cls = out[:, 0, :]  # [B,D]
        patch = out[:, 1:, :]
        pmean = patch.mean(dim=1)
        pstd = patch.std(dim=1)
        feat = torch.cat([cls, pmean, pstd], dim=1)  # [B, 3D]
        xs.append(feat.cpu().numpy().astype(np.float32))
        ys.append(targets.numpy().astype(np.int64))
        done += int(targets.shape[0])
        if done % 100 == 0 or done == total:
            print(f"[embed] {done}/{total} extracted, elapsed={time.time()-t0:.1f}s", flush=True)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _topk_acc(proba: np.ndarray, y_true: np.ndarray, k: int = 5) -> float:
    kk = min(max(1, int(k)), proba.shape[1])
    topk = np.argpartition(-proba, kth=kk - 1, axis=1)[:, :kk]
    return float((topk == y_true.reshape(-1, 1)).any(axis=1).mean())


def _eval_model(name: str, model: object, xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray, yva: np.ndarray) -> dict:
    t0 = time.time()
    model.fit(xtr, ytr)
    pred = model.predict(xva)
    top1 = float(accuracy_score(yva, pred))
    top5 = 0.0
    if hasattr(model, "predict_proba"):
        try:
            top5 = _topk_acc(model.predict_proba(xva), yva, k=5)
        except Exception:
            top5 = 0.0
    row = {"model": name, "top1": round(top1, 6), "top5": round(top5, 6), "seconds": round(time.time() - t0, 2)}
    print(f"[result] {name}: top1={top1:.4f} top5={top5:.4f}", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="WLASL: VideoMAE embedding + ML classifiers.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=119)
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--max-train-samples", type=int, default=5000)
    ap.add_argument("--max-val-samples", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--pretrained-name", default="MCG-NJU/videomae-base")
    ap.add_argument("--run-name", default="wlasl_videomae_embed_ml")
    args = ap.parse_args()

    out_dir = _ROOT / "artifacts" / "reports" / "gesture"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.run_name}.json"
    out_csv = out_dir / f"{args.run_name}.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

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
    print(f"[data] train={len(train_ds)} val={len(val_ds)} classes={len(train_ds.label_to_idx)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate)

    model, mean, std = _build_videomae_backbone(args.pretrained_name, device)
    x_train, y_train = _extract_xy(train_loader, model, mean, std, device)
    x_val, y_val = _extract_xy(val_loader, model, mean, std, device)
    print(f"[feature] x_train={x_train.shape} x_val={x_val.shape}")

    models = {
        "lr": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=6000))]),
        "rf": RandomForestClassifier(
            n_estimators=1200, random_state=42, n_jobs=-1, class_weight="balanced_subsample", max_features="sqrt"
        ),
        "xgb": XGBClassifier(
            n_estimators=900,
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
    }

    rows = []
    for name, clf in models.items():
        rows.append(_eval_model(name, clf, x_train, y_train, x_val, y_val))
    rows = sorted(rows, key=lambda r: float(r["top1"]), reverse=True)

    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["model", "top1", "top5", "seconds"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"[done] {out_json}")
    print(f"[done] {out_csv}")
    print(f"[best] {rows[0] if rows else {}}")


if __name__ == "__main__":
    main()
