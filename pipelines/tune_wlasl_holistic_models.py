from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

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


def _concat(bank: dict[str, np.ndarray], features: list[str]) -> np.ndarray:
    return np.concatenate([bank[f] for f in features], axis=1)


def _make_models(seed: int) -> dict[str, object]:
    return {
        "rf_sqrt": RandomForestClassifier(
            n_estimators=1200,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
        ),
        "rf_log2": RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="log2",
            min_samples_leaf=1,
        ),
        "rf_leaf2": RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=2,
        ),
        "rf_leaf4": RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=4,
        ),
        "rf_entropy_leaf2": RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=2,
            criterion="entropy",
        ),
        "rf_logloss_leaf2": RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=2,
            criterion="log_loss",
        ),
        "rf_half_leaf2": RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features=0.5,
            min_samples_leaf=2,
        ),
        "rf_noboot_leaf2": RandomForestClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=2,
            bootstrap=False,
        ),
        "extratrees": ExtraTreesClassifier(
            n_estimators=1600,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced",
            max_features="sqrt",
        ),
        "extratrees_leaf2": ExtraTreesClassifier(
            n_estimators=1800,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced",
            max_features="sqrt",
            min_samples_leaf=2,
        ),
        "extratrees_entropy": ExtraTreesClassifier(
            n_estimators=1800,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced",
            max_features="sqrt",
            criterion="entropy",
        ),
        "extratrees_log2": ExtraTreesClassifier(
            n_estimators=2000,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced",
            max_features="log2",
        ),
        "svc_rbf": Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, gamma="scale"))]),
        "svc_linear": Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(C=1.0, dual=False, max_iter=8000))]),
        "pca_svc_rbf": Pipeline(
            [("scaler", StandardScaler()), ("pca", PCA(n_components=0.98, svd_solver="full")), ("clf", SVC(C=3.0, gamma="scale"))]
        ),
        "lda_shrinkage": Pipeline(
            [("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]
        ),
    }


def _eval_model(model: object, x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray) -> float:
    model.fit(x_train, y_train)
    pred = model.predict(x_eval)
    return float(accuracy_score(y_eval, pred))


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast model sweep on cached WLASL holistic features.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--json-path", default="")
    ap.add_argument("--top-k-classes", type=int, default=30)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--sample-frames", type=int, default=12)
    ap.add_argument("--feature-sets", nargs="+", default=["holistic", "deep+holistic", "hand", "deep+hand"])
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="wlasl_holistic_model_sweep")
    args = ap.parse_args()

    if args.json_path:
        os.environ["WLASL_JSON"] = args.json_path

    common = dict(
        data_root=args.data_root,
        top_k=args.top_k_classes,
        return_frames=False,
        sequence_length=16,
        input_size=args.input_size,
    )
    train_ds = WLASLDataset(split="train", **common)
    val_ds = WLASLDataset(split="val", **common)
    test_ds = WLASLDataset(split="test", **common)

    requested_features = sorted({part for spec in args.feature_sets for part in str(spec).split("+")})
    train_bank, y_train = _load_split(train_ds, requested_features, args.sample_frames)
    val_bank, y_val = _load_split(val_ds, requested_features, args.sample_frames)
    test_bank, y_test = _load_split(test_ds, requested_features, args.sample_frames)
    trainval_bank = {k: np.concatenate([train_bank[k], val_bank[k]], axis=0) for k in requested_features}
    y_trainval = np.concatenate([y_train, y_val], axis=0)

    rows: list[dict[str, Any]] = []
    models = _make_models(args.seed)
    if args.models:
        wanted = {str(x).strip() for x in args.models if str(x).strip()}
        models = {k: v for k, v in models.items() if k in wanted}
        if not models:
            raise ValueError(f"No valid models selected from: {sorted(wanted)}")
    for feature_spec in args.feature_sets:
        features = [x.strip() for x in str(feature_spec).split("+") if x.strip()]
        x_train = _concat(train_bank, features)
        x_val = _concat(val_bank, features)
        x_trainval = _concat(trainval_bank, features)
        x_test = _concat(test_bank, features)

        for model_name, model in models.items():
            val_acc = _eval_model(model, x_train, y_train, x_val, y_val)
            test_acc = _eval_model(model, x_trainval, y_trainval, x_test, y_test)
            row = {
                "feature_spec": feature_spec,
                "model": model_name,
                "val_acc": val_acc,
                "test_acc": test_acc,
                "train_samples": int(len(y_train)),
                "val_samples": int(len(y_val)),
                "test_samples": int(len(y_test)),
                "feature_dim": int(x_train.shape[1]),
            }
            rows.append(row)
            print(
                f"[result] features={feature_spec} model={model_name} "
                f"val={val_acc:.4f} test={test_acc:.4f}",
                flush=True,
            )

    rows.sort(key=lambda r: (float(r["val_acc"]), float(r["test_acc"])), reverse=True)
    out = {
        "run_name": args.run_name,
        "top_k_classes": int(args.top_k_classes),
        "json_path": str(args.json_path) if args.json_path else os.environ.get("WLASL_JSON", ""),
        "feature_sets": [str(x) for x in args.feature_sets],
        "results": rows,
    }
    out_path = _ROOT / "artifacts" / "reports" / "gesture" / f"{args.run_name}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[report] {out_path}")


if __name__ == "__main__":
    main()
