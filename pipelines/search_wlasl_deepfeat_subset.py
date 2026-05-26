from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipelines.run_wlasl_ml_deepfeat import _build_backbone, _extract_video_feature  # noqa: E402
from preprocess.video_preprocess import read_video_tensor  # noqa: E402


def _is_video_readable(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False
    ok, _ = cap.read()
    cap.release()
    return bool(ok)


def _build_video_map(video_root: Path, extra_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for root in (video_root, extra_root):
        if not root.is_dir():
            continue
        for p in root.rglob("*.mp4"):
            out.setdefault(p.stem, p)
    return out


def _load_local_wlasl_samples(data_root: Path, json_path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    with open(json_path, encoding="utf-8") as f:
        classes = json.load(f)

    video_map = _build_video_map(
        video_root=data_root / "huggingface" / "data",
        extra_root=data_root / "extra_videos",
    )
    kept: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "total": 0})

    for cls in classes:
        gloss = str(cls.get("gloss", "")).strip()
        if not gloss:
            continue
        for inst in cls.get("instances", []):
            split = str(inst.get("split", "")).strip()
            video_id = str(inst.get("video_id", "")).strip()
            if split not in {"train", "val", "test"} or not video_id:
                continue
            path = video_map.get(video_id)
            if path is None or not _is_video_readable(path):
                continue
            row = {
                "video_id": video_id,
                "video_path": str(path),
                "label": gloss,
                "split": split,
                "bbox": inst.get("bbox"),
            }
            kept.append(row)
            counts[gloss][split] += 1
            counts[gloss]["total"] += 1
    return kept, counts


def _pick_candidates(
    counts: dict[str, dict[str, int]],
    candidate_count: int,
    min_train: int,
    min_val: int,
    min_test: int,
) -> list[str]:
    rows = []
    for label, c in counts.items():
        if c["train"] < min_train or c["val"] < min_val or c["test"] < min_test:
            continue
        rows.append((label, c["train"], c["val"], c["test"], c["total"]))
    rows.sort(key=lambda x: (-x[4], -x[1], x[0]))
    return [label for label, *_ in rows[:candidate_count]]


def _feature_cache_path(cache_dir: Path, video_id: str, sequence_length: int, input_size: int, sample_frames: int) -> Path:
    return cache_dir / f"{video_id}_t{sequence_length}_s{input_size}_f{sample_frames}.npy"


def _extract_feature_for_sample(
    sample: dict[str, Any],
    backbone: torch.nn.Module,
    sequence_length: int,
    input_size: int,
    sample_frames: int,
    cache_dir: Path,
) -> np.ndarray:
    cache_path = _feature_cache_path(cache_dir, str(sample["video_id"]), sequence_length, input_size, sample_frames)
    if cache_path.is_file():
        return np.load(cache_path)

    bbox = tuple(sample["bbox"]) if sample.get("bbox") else None
    frames = read_video_tensor(
        sample["video_path"],
        sequence_length=sequence_length,
        input_size=input_size,
        bbox=bbox,
    )
    feat = _extract_video_feature(frames, backbone, sample_frames=sample_frames)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, feat)
    return feat


def _build_arrays(
    samples: list[dict[str, Any]],
    labels: list[str],
    feature_bank: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    label_to_idx = {label: i for i, label in enumerate(labels)}
    x = np.stack([feature_bank[str(s["video_id"])] for s in samples], axis=0)
    y = np.array([label_to_idx[str(s["label"])] for s in samples], dtype=np.int64)
    return x, y


def _build_models(seed: int) -> dict[str, Any]:
    return {
        "lr": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))]),
        "svm_rbf": Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, gamma="scale"))]),
        "rf": RandomForestClassifier(
            n_estimators=1000,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Search a WLASL deployable subset using deep video features.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--json-path", default="")
    ap.add_argument("--candidate-count", type=int, default=12)
    ap.add_argument("--subset-sizes", type=int, nargs="+", default=[6, 7, 8])
    ap.add_argument("--min-train", type=int, default=6)
    ap.add_argument("--min-val", type=int, default=1)
    ap.add_argument("--min-test", type=int, default=1)
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--sample-frames", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-n-report", type=int, default=20)
    ap.add_argument("--run-name", default="wlasl_deepfeat_subset_search")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    json_path = Path(args.json_path) if args.json_path else data_root / "wlasl_repo" / "start_kit" / "WLASL_v0.3.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"WLASL json not found: {json_path}")

    all_samples, counts = _load_local_wlasl_samples(data_root, json_path)
    candidates = _pick_candidates(
        counts=counts,
        candidate_count=args.candidate_count,
        min_train=args.min_train,
        min_val=args.min_val,
        min_test=args.min_test,
    )
    if not candidates:
        raise RuntimeError("No candidate labels satisfy the split-count constraints.")
    print(f"[candidates] {candidates}")
    print(f"[candidate_counts] { {label: counts[label] for label in candidates} }")

    selected_samples = [s for s in all_samples if str(s["label"]) in set(candidates)]
    selected_samples.sort(key=lambda s: (str(s["label"]), str(s["split"]), str(s["video_id"])))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, _ = _build_backbone(device)
    cache_dir = _ROOT / "artifacts" / "cache" / "gesture" / "wlasl_deepfeat_subset_search"
    cache_dir.mkdir(parents=True, exist_ok=True)

    feature_bank: dict[str, np.ndarray] = {}
    for idx, sample in enumerate(selected_samples, start=1):
        feature_bank[str(sample["video_id"])] = _extract_feature_for_sample(
            sample=sample,
            backbone=backbone,
            sequence_length=args.sequence_length,
            input_size=args.input_size,
            sample_frames=args.sample_frames,
            cache_dir=cache_dir,
        )
        if idx % 50 == 0 or idx == len(selected_samples):
            print(f"[feat] {idx}/{len(selected_samples)} done", flush=True)

    models = _build_models(args.seed)
    rows: list[dict[str, Any]] = []
    candidate_counts = {label: counts[label] for label in candidates}
    for subset_size in args.subset_sizes:
        if subset_size > len(candidates):
            continue
        for combo in itertools.combinations(candidates, subset_size):
            combo_set = set(combo)
            train_samples = [s for s in selected_samples if str(s["label"]) in combo_set and str(s["split"]) == "train"]
            val_samples = [s for s in selected_samples if str(s["label"]) in combo_set and str(s["split"]) == "val"]
            test_samples = [s for s in selected_samples if str(s["label"]) in combo_set and str(s["split"]) == "test"]
            if not train_samples or not val_samples or not test_samples:
                continue
            x_train, y_train = _build_arrays(train_samples, list(combo), feature_bank)
            x_val, y_val = _build_arrays(val_samples, list(combo), feature_bank)
            x_trainval, y_trainval = _build_arrays(train_samples + val_samples, list(combo), feature_bank)
            x_test, y_test = _build_arrays(test_samples, list(combo), feature_bank)

            for model_name, model in models.items():
                model.fit(x_train, y_train)
                val_pred = model.predict(x_val)
                val_acc = float(accuracy_score(y_val, val_pred))

                model.fit(x_trainval, y_trainval)
                test_pred = model.predict(x_test)
                test_acc = float(accuracy_score(y_test, test_pred))

                rows.append(
                    {
                        "subset_size": subset_size,
                        "labels": list(combo),
                        "model": model_name,
                        "val_acc": val_acc,
                        "test_acc": test_acc,
                        "train_samples": int(len(y_train)),
                        "val_samples": int(len(y_val)),
                        "test_samples": int(len(y_test)),
                    }
                )

    rows.sort(key=lambda r: (float(r["val_acc"]), float(r["test_acc"])), reverse=True)
    out = {
        "run_name": args.run_name,
        "data_root": str(data_root),
        "json_path": str(json_path),
        "candidate_labels": candidates,
        "candidate_counts": candidate_counts,
        "sequence_length": int(args.sequence_length),
        "input_size": int(args.input_size),
        "sample_frames": int(args.sample_frames),
        "results": rows[: max(1, int(args.top_n_report))],
        "total_results": int(len(rows)),
    }
    out_path = _ROOT / "artifacts" / "reports" / "gesture" / f"{args.run_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[top_results]")
    for row in out["results"][:10]:
        print(row)
    print(f"[report] {out_path}")


if __name__ == "__main__":
    main()
