from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402


def _cache_path(feature_name: str, video_id: str, sample_frames: int, input_size: int) -> Path:
    return _ROOT / "artifacts" / "cache" / "gesture" / "wlasl_fusion_features" / feature_name / f"{video_id}_f{sample_frames}_s{input_size}.npy"


def _load_split(ds: WLASLDataset, feature_names: list[str], sample_frames: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    x_bank: dict[str, list[np.ndarray]] = {name: [] for name in feature_names}
    ys: list[int] = []
    for row in ds.samples:
        video_id = str(row["video_id"])
        ys.append(int(row["target"]))
        for feature_name in feature_names:
            path = _cache_path(feature_name, video_id, sample_frames, ds.input_size)
            if not path.is_file():
                raise FileNotFoundError(f"Missing cached feature: {path}")
            x_bank[feature_name].append(np.load(path).astype(np.float32))
    mats = {k: np.stack(v, axis=0).astype(np.float32) for k, v in x_bank.items()}
    y = np.array(ys, dtype=np.int64)
    return mats, y


def _concat(bank: dict[str, np.ndarray], feature_spec: str) -> np.ndarray:
    features = [x.strip() for x in str(feature_spec).split("+") if x.strip()]
    return np.concatenate([bank[f] for f in features], axis=1)


def _make_model(model_key: str, seed: int) -> RandomForestClassifier:
    key = model_key.strip().lower()
    if key == "rf_sqrt":
        return RandomForestClassifier(
            n_estimators=1200,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
        )
    if key == "rf_leaf2":
        return RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=2,
        )
    if key == "rf_noboot_leaf2":
        return RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=2,
            bootstrap=False,
        )
    raise ValueError(f"Unsupported model key: {model_key}")


def _fit_predict_proba(
    model_key: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    seed: int,
) -> np.ndarray:
    model = _make_model(model_key, seed)
    model.fit(x_train, y_train)
    return np.asarray(model.predict_proba(x_eval), dtype=np.float32)


def _topk_acc(proba: np.ndarray, y_true: np.ndarray, k: int = 5) -> float:
    kk = min(max(1, int(k)), proba.shape[1])
    topk = np.argpartition(-proba, kth=kk - 1, axis=1)[:, :kk]
    return float((topk == y_true.reshape(-1, 1)).any(axis=1).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description="Weighted ensemble over cached WLASL feature/model combinations.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--json-path", default="")
    ap.add_argument("--top-k-classes", type=int, default=30)
    ap.add_argument(
        "--members",
        nargs="+",
        required=True,
        help="Member spec: feature_spec@f<sample_frames>@model_key, e.g. holistic@f12@rf_noboot_leaf2",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="wlasl_cached_weighted_ensemble")
    args = ap.parse_args()

    if args.json_path:
        os.environ["WLASL_JSON"] = args.json_path

    common = dict(
        data_root=args.data_root,
        top_k=args.top_k_classes,
        return_frames=False,
        sequence_length=16,
        input_size=160,
    )
    train_ds = WLASLDataset(split="train", **common)
    val_ds = WLASLDataset(split="val", **common)
    test_ds = WLASLDataset(split="test", **common)

    parsed_members: list[dict[str, Any]] = []
    needed_by_frames: dict[int, set[str]] = {}
    for spec in args.members:
        feature_spec, frame_part, model_key = str(spec).split("@")
        sample_frames = int(frame_part.lower().replace("f", ""))
        feature_parts = [x.strip() for x in feature_spec.split("+") if x.strip()]
        parsed_members.append(
            {
                "name": str(spec),
                "feature_spec": feature_spec,
                "sample_frames": sample_frames,
                "model_key": model_key,
            }
        )
        needed_by_frames.setdefault(sample_frames, set()).update(feature_parts)

    banks_train: dict[int, dict[str, np.ndarray]] = {}
    banks_val: dict[int, dict[str, np.ndarray]] = {}
    banks_test: dict[int, dict[str, np.ndarray]] = {}
    y_train = y_val = y_test = None
    for sample_frames, feature_names in sorted(needed_by_frames.items()):
        train_bank, y_train = _load_split(train_ds, sorted(feature_names), sample_frames)
        val_bank, y_val = _load_split(val_ds, sorted(feature_names), sample_frames)
        test_bank, y_test = _load_split(test_ds, sorted(feature_names), sample_frames)
        banks_train[sample_frames] = train_bank
        banks_val[sample_frames] = val_bank
        banks_test[sample_frames] = test_bank
    assert y_train is not None and y_val is not None and y_test is not None
    y_trainval = np.concatenate([y_train, y_val], axis=0)

    val_probs: list[np.ndarray] = []
    test_probs: list[np.ndarray] = []
    member_rows: list[dict[str, Any]] = []
    for idx, member in enumerate(parsed_members):
        sample_frames = int(member["sample_frames"])
        x_train = _concat(banks_train[sample_frames], str(member["feature_spec"]))
        x_val = _concat(banks_val[sample_frames], str(member["feature_spec"]))
        x_trainval = np.concatenate([x_train, x_val], axis=0)
        x_test = _concat(banks_test[sample_frames], str(member["feature_spec"]))

        p_val = _fit_predict_proba(str(member["model_key"]), x_train, y_train, x_val, args.seed + idx)
        p_test = _fit_predict_proba(str(member["model_key"]), x_trainval, y_trainval, x_test, args.seed + idx)
        val_probs.append(p_val)
        test_probs.append(p_test)

        row = {
            "name": str(member["name"]),
            "val_top1": float(accuracy_score(y_val, np.argmax(p_val, axis=1))),
            "val_top5": _topk_acc(p_val, y_val, k=5),
            "test_top1": float(accuracy_score(y_test, np.argmax(p_test, axis=1))),
            "test_top5": _topk_acc(p_test, y_test, k=5),
        }
        member_rows.append(row)
        print(f"[member] {row}", flush=True)

    best = {"weights": None, "val_top1": -1.0, "val_top5": -1.0}
    grid = [0.0, 0.5, 1.0, 1.5, 2.0]
    for ws in itertools.product(grid, repeat=len(parsed_members)):
        weights = np.asarray(ws, dtype=np.float32)
        if float(weights.sum()) <= 0.0:
            continue
        combined_val = sum(w * p for w, p in zip(weights, val_probs, strict=False)) / float(weights.sum())
        val_top1 = float(accuracy_score(y_val, np.argmax(combined_val, axis=1)))
        if val_top1 > float(best["val_top1"]):
            best = {
                "weights": weights.tolist(),
                "val_top1": val_top1,
                "val_top5": _topk_acc(combined_val, y_val, k=5),
            }

    weights = np.asarray(best["weights"], dtype=np.float32)
    combined_test = sum(w * p for w, p in zip(weights, test_probs, strict=False)) / float(weights.sum())
    out = {
        "run_name": args.run_name,
        "members": parsed_members,
        "member_results": member_rows,
        "best_val_weights": {
            row["name"]: float(w) for row, w in zip(member_rows, weights.tolist(), strict=False)
        },
        "val_top1": float(best["val_top1"]),
        "val_top5": float(best["val_top5"]),
        "test_top1": float(accuracy_score(y_test, np.argmax(combined_test, axis=1))),
        "test_top5": _topk_acc(combined_test, y_test, k=5),
    }
    out_path = _ROOT / "artifacts" / "reports" / "gesture" / f"{args.run_name}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ensemble] {json.dumps(out, ensure_ascii=False, indent=2)}")
    print(f"[report] {out_path}")


if __name__ == "__main__":
    main()
