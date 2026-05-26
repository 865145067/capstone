from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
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


def _fit_lr(x: np.ndarray, y: np.ndarray) -> Pipeline:
    clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=5000))])
    clf.fit(x, y)
    return clf


def _class_centroids(x: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    d = x.shape[1]
    out = np.zeros((n_classes, d), dtype=np.float32)
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        out[c] = x[idx].mean(axis=0)
    return out


def _hierarchical_eval(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, n_groups: int, random_state: int = 42
) -> dict:
    n_classes = int(np.max(y_train) + 1)
    cents = _class_centroids(x_train, y_train, n_classes=n_classes)
    # Cluster classes -> groups
    km = KMeans(n_clusters=n_groups, random_state=random_state, n_init=20)
    class_group = km.fit_predict(cents)  # [n_classes]

    # First stage: sample -> group
    y_train_group = class_group[y_train]
    group_clf = _fit_lr(x_train, y_train_group)

    # Second stage: per-group class classifier
    group_to_classes: dict[int, list[int]] = defaultdict(list)
    for cls, gid in enumerate(class_group.tolist()):
        group_to_classes[int(gid)].append(int(cls))

    second_stage: dict[int, object] = {}
    for gid, cls_list in group_to_classes.items():
        idx = np.where(np.isin(y_train, np.array(cls_list)))[0]
        xg = x_train[idx]
        yg = y_train[idx]
        if len(np.unique(yg)) <= 1:
            second_stage[gid] = int(cls_list[0])
            continue
        second_stage[gid] = _fit_lr(xg, yg)

    # Inference: predict group -> predict class inside group
    pred_groups = group_clf.predict(x_val)
    final_pred = np.zeros_like(y_val)
    for i, gid in enumerate(pred_groups.tolist()):
        model = second_stage.get(int(gid))
        if model is None:
            # fallback: majority class in this group from train
            cls_list = group_to_classes[int(gid)]
            idx = np.where(np.isin(y_train, np.array(cls_list)))[0]
            maj = Counter(y_train[idx].tolist()).most_common(1)[0][0]
            final_pred[i] = int(maj)
        elif isinstance(model, int):
            final_pred[i] = model
        else:
            final_pred[i] = int(model.predict(x_val[i : i + 1])[0])

    top1 = float(accuracy_score(y_val, final_pred))
    return {
        "n_groups": int(n_groups),
        "top1": round(top1, 6),
        "group_sizes": sorted([len(v) for v in group_to_classes.values()], reverse=True),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hierarchical ML for WLASL: group classes first, then intra-group classify.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=119)
    ap.add_argument("--sample-frames", type=int, default=12)
    ap.add_argument("--group-candidates", type=int, nargs="+", default=[6, 8, 10, 12, 16])
    ap.add_argument("--run-name", default="wlasl_hierarchical_ml")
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
    print(f"[feature] x_train={x_train.shape} x_val={x_val.shape}", flush=True)

    # Flat baseline for direct comparison
    flat = _fit_lr(x_train, y_train)
    flat_pred = flat.predict(x_val)
    flat_top1 = float(accuracy_score(y_val, flat_pred))
    print(f"[baseline] flat_lr_top1={flat_top1:.4f}", flush=True)

    rows = [{"type": "flat_lr", "top1": round(flat_top1, 6)}]
    best = {"type": "flat_lr", "top1": round(flat_top1, 6)}

    for ng in args.group_candidates:
        t0 = time.time()
        r = _hierarchical_eval(x_train, y_train, x_val, y_val, n_groups=int(ng))
        r["type"] = "hierarchical_lr"
        r["seconds"] = round(time.time() - t0, 2)
        rows.append(r)
        print(f"[hier] groups={ng} top1={r['top1']:.4f} time={r['seconds']:.1f}s", flush=True)
        if float(r["top1"]) > float(best["top1"]):
            best = r

    rows_sorted = sorted(rows, key=lambda x: float(x["top1"]), reverse=True)
    out.write_text(json.dumps(rows_sorted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[best]", best)
    print("[report]", out)


if __name__ == "__main__":
    main()
