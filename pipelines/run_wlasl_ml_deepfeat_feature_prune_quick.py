from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402
from pipelines.run_wlasl_ml_deepfeat import _build_backbone, _extract_video_feature  # noqa: E402


def _build_xy(ds: WLASLDataset, backbone: torch.nn.Module, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    t0 = time.time()
    for i in range(len(ds)):
        it = ds[i]
        xs.append(_extract_video_feature(it["frames"], backbone, sample_frames=sample_frames))
        ys.append(int(it["target"].item()))
        if (i + 1) % 100 == 0:
            print(f"[extract] {i+1}/{len(ds)} elapsed={time.time()-t0:.1f}s", flush=True)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _eval(name: str, model: object, xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray, yva: np.ndarray) -> dict:
    t0 = time.time()
    model.fit(xtr, ytr)
    pred = model.predict(xva)
    acc = float(accuracy_score(yva, pred))
    sec = time.time() - t0
    print(f"[result] {name}: top1={acc:.4f} time={sec:.1f}s", flush=True)
    return {"name": name, "top1": round(acc, 6), "seconds": round(sec, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=119)
    ap.add_argument("--sample-frames", type=int, default=12)
    ap.add_argument("--run-name", default="wlasl_deepfeat_prune_quick")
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
    print(f"[data] train={len(train_ds)} val={len(val_ds)} classes={len(train_ds.label_to_idx)}")
    xtr, ytr = _build_xy(train_ds, backbone, args.sample_frames)
    xva, yva = _build_xy(val_ds, backbone, args.sample_frames)
    print(f"[feature] xtr={xtr.shape} xva={xva.shape}")

    rows: list[dict] = []
    rows.append(
        _eval(
            "baseline_lr",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=4000))]),
            xtr,
            ytr,
            xva,
            yva,
        )
    )
    rows.append(
        _eval(
            "var_lr",
            Pipeline(
                [("var", VarianceThreshold(1e-8)), ("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=4000))]
            ),
            xtr,
            ytr,
            xva,
            yva,
        )
    )
    for k in (128, 256, 512, 768):
        rows.append(
            _eval(
                f"fclassif{k}_lr",
                Pipeline(
                    [
                        ("sel", SelectKBest(score_func=f_classif, k=min(k, xtr.shape[1]))),
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=4000)),
                    ]
                ),
                xtr,
                ytr,
                xva,
                yva,
            )
        )
    for n in (64, 128, 256, 512):
        rows.append(
            _eval(
                f"pca{n}_lr",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=min(n, xtr.shape[1]), random_state=42)),
                        ("clf", LogisticRegression(max_iter=4000)),
                    ]
                ),
                xtr,
                ytr,
                xva,
                yva,
            )
        )

    rows.sort(key=lambda r: float(r["top1"]), reverse=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[best]", rows[0] if rows else {})
    print("[report]", out)


if __name__ == "__main__":
    main()
