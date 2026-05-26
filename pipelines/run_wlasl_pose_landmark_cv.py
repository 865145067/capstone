from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional fallback
    XGBClassifier = None

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.video_preprocess import _sample_indices  # noqa: E402


POSE_LANDMARK_IDS = [
    0,   # nose
    9,   # mouth_left
    10,  # mouth_right
    11,  # left_shoulder
    12,  # right_shoulder
    13,  # left_elbow
    14,  # right_elbow
    15,  # left_wrist
    16,  # right_wrist
    17,  # left_pinky
    18,  # right_pinky
    19,  # left_index
    20,  # right_index
    21,  # left_thumb
    22,  # right_thumb
]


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


def _read_sampled_rgb_frames(
    video_path: Path,
    sample_frames: int,
    bbox: tuple[int, int, int, int] | None,
    crop_margin: float,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from video: {video_path}")

    idx = _sample_indices(len(frames), int(sample_frames))
    out: list[np.ndarray] = []
    for i in idx:
        fr = frames[int(i)]
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            h, w = fr.shape[:2]
            bw = max(1, int(x2) - int(x1))
            bh = max(1, int(y2) - int(y1))
            pad_x = int(bw * crop_margin)
            pad_y = int(bh * crop_margin)
            x1 = max(0, int(x1) - pad_x)
            y1 = max(0, int(y1) - pad_y)
            x2 = min(w, int(x2) + pad_x)
            y2 = min(h, int(y2) + pad_y)
            if x2 > x1 and y2 > y1:
                fr = fr[y1:y2, x1:x2]
        out.append(fr)
    return out


def _normalized_pose_vector(result: Any) -> np.ndarray:
    dim = len(POSE_LANDMARK_IDS) * 4
    vec = np.zeros((dim,), dtype=np.float32)
    pose_list = getattr(result, "pose_landmarks", None)
    if not pose_list:
        return vec

    pts = pose_list[0]
    if not pts or len(pts) <= max(POSE_LANDMARK_IDS):
        return vec

    ls = pts[11]
    rs = pts[12]
    cx = float(ls.x + rs.x) * 0.5
    cy = float(ls.y + rs.y) * 0.5
    scale = float(np.hypot(ls.x - rs.x, ls.y - rs.y))
    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1.0

    for j, idx in enumerate(POSE_LANDMARK_IDS):
        lm = pts[idx]
        base = j * 4
        vec[base + 0] = float(lm.x - cx) / scale
        vec[base + 1] = float(lm.y - cy) / scale
        vec[base + 2] = float(lm.z) / scale
        vis = getattr(lm, "visibility", None)
        vec[base + 3] = float(vis) if vis is not None else 1.0
    return vec


def _make_video_feature(seq: np.ndarray) -> np.ndarray:
    if seq.ndim != 2:
        raise ValueError(f"Expected [T,D] pose sequence, got {seq.shape}")
    if seq.shape[0] < 2:
        diff = np.zeros_like(seq)
    else:
        diff = np.diff(seq, axis=0)
    stats = [
        seq.mean(axis=0),
        seq.std(axis=0),
        seq.min(axis=0),
        seq.max(axis=0),
        seq[0],
        seq[-1],
        diff.mean(axis=0) if diff.size else np.zeros((seq.shape[1],), dtype=np.float32),
        diff.std(axis=0) if diff.size else np.zeros((seq.shape[1],), dtype=np.float32),
    ]
    return np.concatenate([seq.reshape(-1), diff.reshape(-1), *stats], axis=0).astype(np.float32)


def _cache_path(cache_dir: Path, video_id: str, sample_frames: int, crop_margin: float) -> Path:
    tag = f"{video_id}_f{sample_frames}_m{int(round(crop_margin * 100)):02d}.npy"
    return cache_dir / tag


def _extract_feature(
    item: dict[str, Any],
    landmarker: Any,
    sample_frames: int,
    crop_margin: float,
    cache_dir: Path,
) -> np.ndarray:
    cache_path = _cache_path(cache_dir, str(item["video_id"]), sample_frames, crop_margin)
    if cache_path.is_file():
        return np.load(cache_path)

    frames = _read_sampled_rgb_frames(
        video_path=Path(str(item["video_path"])),
        sample_frames=sample_frames,
        bbox=tuple(item["bbox"]) if item.get("bbox") else None,
        crop_margin=crop_margin,
    )
    seq = []
    for fr in frames:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=fr)
        result = landmarker.detect(image)
        seq.append(_normalized_pose_vector(result))
    seq_arr = np.stack(seq, axis=0).astype(np.float32)
    feat = _make_video_feature(seq_arr)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, feat)
    return feat


def _load_local_wlasl_samples(data_root: Path, json_path: Path) -> tuple[list[dict[str, Any]], list[tuple[str, int]]]:
    with open(json_path, encoding="utf-8") as f:
        classes = json.load(f)

    video_map = _build_video_map(
        video_root=data_root / "huggingface" / "data",
        extra_root=data_root / "extra_videos",
    )
    kept: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for cls in classes:
        gloss = str(cls.get("gloss", "")).strip()
        if not gloss:
            continue
        for inst in cls.get("instances", []):
            video_id = str(inst.get("video_id", "")).strip()
            if not video_id:
                continue
            path = video_map.get(video_id)
            if path is None or not _is_video_readable(path):
                continue
            row = {
                "video_id": video_id,
                "video_path": str(path),
                "label": gloss,
                "split": str(inst.get("split", "")).strip(),
                "bbox": inst.get("bbox"),
            }
            kept.append(row)
            counts[gloss] += 1
    return kept, counts.most_common()


def _select_samples(
    all_samples: list[dict[str, Any]],
    class_ranking: list[tuple[str, int]],
    class_count: int,
    min_total: int,
    max_per_class: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    labels = [label for label, total in class_ranking if total >= min_total][:class_count]
    if len(labels) < class_count:
        raise RuntimeError(
            f"Only found {len(labels)} classes with >= {min_total} local samples; requested {class_count}."
        )

    label_set = set(labels)
    per_label_seen: Counter[str] = Counter()
    out: list[dict[str, Any]] = []
    for row in all_samples:
        label = str(row["label"])
        if label not in label_set:
            continue
        if max_per_class is not None and per_label_seen[label] >= int(max_per_class):
            continue
        out.append(row)
        per_label_seen[label] += 1
    return out, labels


def _build_models(seed: int) -> dict[str, Any]:
    models: dict[str, Any] = {
        "lr": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=6000))]),
        "svm_rbf": Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, gamma="scale"))]),
        "rf": RandomForestClassifier(
            n_estimators=1200,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
        ),
    }
    if XGBClassifier is not None:
        models["xgb"] = XGBClassifier(
            n_estimators=800,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.95,
            colsample_bytree=0.95,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
    return models


def main() -> None:
    ap = argparse.ArgumentParser(description="WLASL pose-landmark CV benchmark.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--json-path", default="")
    ap.add_argument("--class-count", type=int, default=10)
    ap.add_argument("--min-total-per-class", type=int, default=12)
    ap.add_argument("--max-per-class", type=int, default=18)
    ap.add_argument("--sample-frames", type=int, default=16)
    ap.add_argument("--crop-margin", type=float, default=0.15)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    json_path = Path(args.json_path) if args.json_path else data_root / "wlasl_repo" / "start_kit" / "WLASL_v0.3.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"WLASL json not found: {json_path}")

    all_samples, class_ranking = _load_local_wlasl_samples(data_root, json_path)
    selected, labels = _select_samples(
        all_samples=all_samples,
        class_ranking=class_ranking,
        class_count=args.class_count,
        min_total=args.min_total_per_class,
        max_per_class=args.max_per_class,
    )
    label_to_idx = {label: i for i, label in enumerate(labels)}
    y = np.array([label_to_idx[str(s["label"])] for s in selected], dtype=np.int64)
    class_counts = Counter(str(s["label"]) for s in selected)
    print(f"[data] classes={labels}")
    print(f"[data] class_counts={dict(class_counts)}")
    print(f"[data] total_samples={len(selected)}")

    run_name = args.run_name.strip() or f"wlasl_pose_cv_c{args.class_count}"
    report_dir = _ROOT / "artifacts" / "reports" / "gesture"
    cache_dir = _ROOT / "artifacts" / "cache" / "gesture" / "wlasl_pose_landmarks"
    report_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"{run_name}.json"

    base_options = mp.tasks.BaseOptions(
        model_asset_path=str(_ROOT / "artifacts" / "models" / "mediapipe" / "pose_landmarker_full.task")
    )
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
    )

    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        x = np.stack(
            [
                _extract_feature(
                    item=s,
                    landmarker=landmarker,
                    sample_frames=args.sample_frames,
                    crop_margin=args.crop_margin,
                    cache_dir=cache_dir,
                )
                for s in selected
            ],
            axis=0,
        )

    splitter = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    models = _build_models(args.seed)
    rows: list[dict[str, Any]] = []
    for model_name, model in models.items():
        fold_acc: list[float] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x, y), start=1):
            model.fit(x[tr_idx], y[tr_idx])
            pred = model.predict(x[va_idx])
            acc = float(accuracy_score(y[va_idx], pred))
            fold_acc.append(acc)
            rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "acc": acc,
                }
            )
            print(f"[fold] model={model_name} fold={fold_idx} acc={acc:.4f}")
        print(f"[mean] model={model_name} acc={float(np.mean(fold_acc)):.4f}")

    summary: dict[str, Any] = {
        "run_name": run_name,
        "data_root": str(data_root),
        "json_path": str(json_path),
        "class_count": int(args.class_count),
        "min_total_per_class": int(args.min_total_per_class),
        "max_per_class": None if args.max_per_class is None else int(args.max_per_class),
        "sample_frames": int(args.sample_frames),
        "crop_margin": float(args.crop_margin),
        "cv_folds": int(args.cv_folds),
        "seed": int(args.seed),
        "labels": labels,
        "class_counts": {k: int(v) for k, v in sorted(class_counts.items(), key=lambda kv: kv[0])},
        "total_samples": int(len(selected)),
        "results": rows,
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[report] {out_path}")


if __name__ == "__main__":
    main()
