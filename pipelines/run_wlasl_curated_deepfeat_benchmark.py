from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipelines.run_wlasl_ml_deepfeat import _build_backbone  # noqa: E402
from pipelines.search_wlasl_deepfeat_subset import (  # noqa: E402
    _extract_feature_for_sample,
    _load_local_wlasl_samples,
)


def _cv_eval(x: np.ndarray, y: np.ndarray, model_name: str, seed: int, folds: int) -> tuple[float, list[dict[str, Any]]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x, y), start=1):
        model = _make_model(model_name, seed)
        model.fit(x[tr_idx], y[tr_idx])
        pred = model.predict(x[va_idx])
        acc = float(accuracy_score(y[va_idx], pred))
        rows.append({"fold": fold_idx, "acc": acc, "n_train": int(len(tr_idx)), "n_val": int(len(va_idx))})
    mean_acc = float(np.mean([r["acc"] for r in rows])) if rows else 0.0
    return mean_acc, rows


def _make_model(model_name: str, seed: int) -> object:
    name = model_name.strip().lower()
    if name == "lr":
        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
    if name == "svm":
        return Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, gamma="scale"))])
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=1200,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
        )
    raise ValueError(f"Unsupported model: {model_name}")


def _build_split_arrays(
    samples: list[dict[str, Any]],
    labels: list[str],
    feat_bank: dict[str, np.ndarray],
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    label_to_idx = {label: i for i, label in enumerate(labels)}
    rows = [s for s in samples if str(s["split"]) == split]
    x = np.stack([feat_bank[str(s["video_id"])] for s in rows], axis=0)
    y = np.array([label_to_idx[str(s["label"])] for s in rows], dtype=np.int64)
    return x, y


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark a curated WLASL subset using ResNet18 deep video features.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--json-path", default="")
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--model", choices=["lr", "svm", "rf"], default="lr")
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--sample-frames", type=int, default=16)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    labels = [str(x).strip() for x in args.labels if str(x).strip()]
    if len(labels) < 2:
        raise ValueError("Need at least two labels.")

    data_root = Path(args.data_root)
    json_path = Path(args.json_path) if args.json_path else data_root / "wlasl_repo" / "start_kit" / "WLASL_v0.3.freq_desc.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"WLASL json not found: {json_path}")

    all_samples, _ = _load_local_wlasl_samples(data_root, json_path)
    selected = [s for s in all_samples if str(s["label"]) in set(labels)]
    selected.sort(key=lambda s: (str(s["label"]), str(s["split"]), str(s["video_id"])))
    if not selected:
        raise RuntimeError("No samples found for the requested labels.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, _ = _build_backbone(device)
    cache_dir = _ROOT / "artifacts" / "cache" / "gesture" / "wlasl_deepfeat_subset_search"
    cache_dir.mkdir(parents=True, exist_ok=True)

    feat_bank: dict[str, np.ndarray] = {}
    class_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "total": 0})
    for idx, sample in enumerate(selected, start=1):
        feat_bank[str(sample["video_id"])] = _extract_feature_for_sample(
            sample=sample,
            backbone=backbone,
            sequence_length=args.sequence_length,
            input_size=args.input_size,
            sample_frames=args.sample_frames,
            cache_dir=cache_dir,
        )
        split = str(sample["split"])
        label = str(sample["label"])
        class_counts[label][split] += 1
        class_counts[label]["total"] += 1
        if idx % 50 == 0 or idx == len(selected):
            print(f"[feat] {idx}/{len(selected)} done", flush=True)

    x_all = np.stack([feat_bank[str(s["video_id"])] for s in selected], axis=0)
    y_all = np.array([labels.index(str(s["label"])) for s in selected], dtype=np.int64)
    mean_cv_acc, cv_rows = _cv_eval(x_all, y_all, args.model, args.seed, args.cv_folds)

    official = None
    if all(class_counts[label]["train"] > 0 and class_counts[label]["val"] > 0 and class_counts[label]["test"] > 0 for label in labels):
        x_train, y_train = _build_split_arrays(selected, labels, feat_bank, "train")
        x_val, y_val = _build_split_arrays(selected, labels, feat_bank, "val")
        x_test, y_test = _build_split_arrays(selected, labels, feat_bank, "test")
        model = _make_model(args.model, args.seed)
        model.fit(x_train, y_train)
        val_acc = float(accuracy_score(y_val, model.predict(x_val)))
        model.fit(np.concatenate([x_train, x_val], axis=0), np.concatenate([y_train, y_val], axis=0))
        test_acc = float(accuracy_score(y_test, model.predict(x_test)))
        official = {
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
            "val_acc": val_acc,
            "test_acc": test_acc,
        }

    out = {
        "run_name": args.run_name.strip() or f"wlasl_curated_{len(labels)}cls_{args.model}",
        "labels": labels,
        "model": args.model,
        "sequence_length": int(args.sequence_length),
        "input_size": int(args.input_size),
        "sample_frames": int(args.sample_frames),
        "cv_folds": int(args.cv_folds),
        "seed": int(args.seed),
        "total_samples": int(len(selected)),
        "class_counts": {k: dict(v) for k, v in sorted(class_counts.items(), key=lambda kv: kv[0])},
        "cv_mean_acc": mean_cv_acc,
        "cv_fold_results": cv_rows,
        "official_split": official,
    }
    out_path = _ROOT / "artifacts" / "reports" / "gesture" / f"{out['run_name']}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[report] {out_path}")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
