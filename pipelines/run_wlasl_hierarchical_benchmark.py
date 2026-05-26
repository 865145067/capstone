from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import KMeans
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
    _pick_candidates,
)


def _make_model(name: str, seed: int) -> object:
    key = name.strip().lower()
    if key == "lr":
        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
    if key == "svm":
        return Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, gamma="scale"))])
    if key == "rf":
        return RandomForestClassifier(
            n_estimators=1200,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
        )
    raise ValueError(f"Unsupported model: {name}")


def _select_samples_by_labels(all_samples: list[dict[str, Any]], labels: list[str]) -> list[dict[str, Any]]:
    rows = [s for s in all_samples if str(s["label"]) in set(labels)]
    rows.sort(key=lambda s: (str(s["label"]), str(s["split"]), str(s["video_id"])))
    return rows


def _build_feature_bank(
    samples: list[dict[str, Any]],
    sequence_length: int,
    input_size: int,
    sample_frames: int,
) -> dict[str, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, _ = _build_backbone(device)
    cache_dir = _ROOT / "artifacts" / "cache" / "gesture" / "wlasl_deepfeat_subset_search"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bank: dict[str, np.ndarray] = {}
    for idx, sample in enumerate(samples, start=1):
        bank[str(sample["video_id"])] = _extract_feature_for_sample(
            sample=sample,
            backbone=backbone,
            sequence_length=sequence_length,
            input_size=input_size,
            sample_frames=sample_frames,
            cache_dir=cache_dir,
        )
        if idx % 100 == 0 or idx == len(samples):
            print(f"[feat] {idx}/{len(samples)} done", flush=True)
    return bank


def _build_arrays(
    samples: list[dict[str, Any]],
    labels: list[str],
    feat_bank: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    label_to_idx = {label: i for i, label in enumerate(labels)}
    x = np.stack([feat_bank[str(s["video_id"])] for s in samples], axis=0)
    y = np.array([label_to_idx[str(s["label"])] for s in samples], dtype=np.int64)
    return x, y


def _constant_pred(target: int, n: int) -> np.ndarray:
    return np.full((n,), int(target), dtype=np.int64)


def _fit_grouping_from_train(
    train_samples: list[dict[str, Any]],
    labels: list[str],
    feat_bank: dict[str, np.ndarray],
    n_groups: int,
    seed: int,
) -> tuple[dict[str, int], dict[int, list[str]]]:
    centroids = []
    ordered_labels = []
    for label in labels:
        feats = [feat_bank[str(s["video_id"])] for s in train_samples if str(s["label"]) == label]
        if not feats:
            continue
        centroids.append(np.stack(feats, axis=0).mean(axis=0))
        ordered_labels.append(label)
    if len(ordered_labels) < 2:
        raise RuntimeError("Not enough labels to build groups.")
    n_clusters = min(max(2, int(n_groups)), len(ordered_labels))
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
    assignments = km.fit_predict(np.stack(centroids, axis=0))
    label_to_group = {label: int(g) for label, g in zip(ordered_labels, assignments)}
    group_to_labels: dict[int, list[str]] = defaultdict(list)
    for label, g in label_to_group.items():
        group_to_labels[int(g)].append(label)
    for g in group_to_labels:
        group_to_labels[g].sort()
    return label_to_group, dict(sorted(group_to_labels.items(), key=lambda kv: kv[0]))


def _flat_cv_eval(
    samples: list[dict[str, Any]],
    labels: list[str],
    feat_bank: dict[str, np.ndarray],
    model_name: str,
    folds: int,
    seed: int,
) -> tuple[float, list[dict[str, Any]]]:
    x, y = _build_arrays(samples, labels, feat_bank)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x, y), start=1):
        model = _make_model(model_name, seed)
        model.fit(x[tr_idx], y[tr_idx])
        pred = model.predict(x[va_idx])
        rows.append({"fold": fold_idx, "acc": float(accuracy_score(y[va_idx], pred))})
    return float(np.mean([r["acc"] for r in rows])), rows


def _hierarchical_cv_eval(
    samples: list[dict[str, Any]],
    labels: list[str],
    feat_bank: dict[str, np.ndarray],
    router_model_name: str,
    expert_model_name: str,
    n_groups: int,
    folds: int,
    seed: int,
) -> dict[str, Any]:
    x, y = _build_arrays(samples, labels, feat_bank)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_rows: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x, y), start=1):
        train_samples = [samples[i] for i in tr_idx]
        val_samples = [samples[i] for i in va_idx]
        label_to_group, group_to_labels = _fit_grouping_from_train(
            train_samples=train_samples,
            labels=labels,
            feat_bank=feat_bank,
            n_groups=n_groups,
            seed=seed + fold_idx,
        )

        x_train = x[tr_idx]
        x_val = x[va_idx]
        y_true_global = y[va_idx]
        y_train_group = np.array([label_to_group[str(s["label"])] for s in train_samples], dtype=np.int64)
        y_val_group = np.array([label_to_group[str(s["label"])] for s in val_samples], dtype=np.int64)

        router = _make_model(router_model_name, seed + fold_idx)
        router.fit(x_train, y_train_group)
        pred_group = router.predict(x_val).astype(np.int64)
        router_acc = float(accuracy_score(y_val_group, pred_group))

        expert_bank: dict[int, tuple[object | None, dict[int, int], int | None]] = {}
        for g, group_labels in group_to_labels.items():
            group_samples = [s for s in train_samples if label_to_group[str(s["label"])] == g]
            if len(group_labels) == 1:
                only_label = group_labels[0]
                expert_bank[g] = (None, {}, labels.index(only_label))
                continue
            local_map = {label: i for i, label in enumerate(group_labels)}
            xg = np.stack([feat_bank[str(s["video_id"])] for s in group_samples], axis=0)
            yg = np.array([local_map[str(s["label"])] for s in group_samples], dtype=np.int64)
            model = _make_model(expert_model_name, seed + fold_idx + g)
            model.fit(xg, yg)
            inverse_map = {i: labels.index(label) for label, i in local_map.items()}
            expert_bank[g] = (model, inverse_map, None)

        end_to_end_pred: list[int] = []
        oracle_pred: list[int] = []
        for sample, feat, true_group in zip(val_samples, x_val, y_val_group, strict=False):
            feat_row = feat.reshape(1, -1)
            pred_g = int(router.predict(feat_row)[0])
            expert_model, inverse_map, constant_global = expert_bank[pred_g]
            if constant_global is not None:
                end_to_end_pred.append(int(constant_global))
            else:
                local_pred = int(expert_model.predict(feat_row)[0])
                end_to_end_pred.append(int(inverse_map[local_pred]))

            oracle_model, oracle_inverse_map, oracle_constant = expert_bank[int(true_group)]
            if oracle_constant is not None:
                oracle_pred.append(int(oracle_constant))
            else:
                oracle_local = int(oracle_model.predict(feat_row)[0])
                oracle_pred.append(int(oracle_inverse_map[oracle_local]))

        end_to_end_acc = float(accuracy_score(y_true_global, np.array(end_to_end_pred, dtype=np.int64)))
        oracle_acc = float(accuracy_score(y_true_global, np.array(oracle_pred, dtype=np.int64)))
        fold_rows.append(
            {
                "fold": fold_idx,
                "router_acc": router_acc,
                "oracle_expert_acc": oracle_acc,
                "end_to_end_acc": end_to_end_acc,
                "group_to_labels": group_to_labels,
            }
        )

    return {
        "router_mean_acc": float(np.mean([r["router_acc"] for r in fold_rows])),
        "oracle_expert_mean_acc": float(np.mean([r["oracle_expert_acc"] for r in fold_rows])),
        "end_to_end_mean_acc": float(np.mean([r["end_to_end_acc"] for r in fold_rows])),
        "fold_results": fold_rows,
    }


def _official_hier_eval(
    samples: list[dict[str, Any]],
    labels: list[str],
    feat_bank: dict[str, np.ndarray],
    router_model_name: str,
    expert_model_name: str,
    n_groups: int,
    seed: int,
) -> dict[str, Any] | None:
    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for s in samples:
        class_counts[str(s["label"])][str(s["split"])] += 1
    if not all(class_counts[label]["train"] > 0 and class_counts[label]["val"] > 0 and class_counts[label]["test"] > 0 for label in labels):
        return None

    train_samples = [s for s in samples if str(s["split"]) == "train"]
    val_samples = [s for s in samples if str(s["split"]) == "val"]
    test_samples = [s for s in samples if str(s["split"]) == "test"]
    label_to_group, group_to_labels = _fit_grouping_from_train(train_samples, labels, feat_bank, n_groups, seed)

    x_train, _ = _build_arrays(train_samples, labels, feat_bank)
    x_val, y_val_global = _build_arrays(val_samples, labels, feat_bank)
    x_test, y_test_global = _build_arrays(test_samples, labels, feat_bank)
    y_train_group = np.array([label_to_group[str(s["label"])] for s in train_samples], dtype=np.int64)
    y_val_group = np.array([label_to_group[str(s["label"])] for s in val_samples], dtype=np.int64)
    y_test_group = np.array([label_to_group[str(s["label"])] for s in test_samples], dtype=np.int64)

    router = _make_model(router_model_name, seed)
    router.fit(x_train, y_train_group)

    expert_bank: dict[int, tuple[object | None, dict[int, int], int | None]] = {}
    for g, group_labels in group_to_labels.items():
        group_samples = [s for s in train_samples + val_samples if label_to_group[str(s["label"])] == g]
        if len(group_labels) == 1:
            only_label = group_labels[0]
            expert_bank[g] = (None, {}, labels.index(only_label))
            continue
        local_map = {label: i for i, label in enumerate(group_labels)}
        xg = np.stack([feat_bank[str(s["video_id"])] for s in group_samples], axis=0)
        yg = np.array([local_map[str(s["label"])] for s in group_samples], dtype=np.int64)
        model = _make_model(expert_model_name, seed + g)
        model.fit(xg, yg)
        inverse_map = {i: labels.index(label) for label, i in local_map.items()}
        expert_bank[g] = (model, inverse_map, None)

    def _predict_end_to_end(eval_samples: list[dict[str, Any]], x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pred_groups = router.predict(x_eval).astype(np.int64)
        pred_global = []
        for sample, feat, pg in zip(eval_samples, x_eval, pred_groups, strict=False):
            feat_row = feat.reshape(1, -1)
            model, inverse_map, constant_global = expert_bank[int(pg)]
            if constant_global is not None:
                pred_global.append(int(constant_global))
            else:
                local_pred = int(model.predict(feat_row)[0])
                pred_global.append(int(inverse_map[local_pred]))
        return pred_groups, np.array(pred_global, dtype=np.int64)

    pred_val_group, pred_val_global = _predict_end_to_end(val_samples, x_val)
    pred_test_group, pred_test_global = _predict_end_to_end(test_samples, x_test)
    return {
        "group_to_labels": group_to_labels,
        "val_router_acc": float(accuracy_score(y_val_group, pred_val_group)),
        "val_end_to_end_acc": float(accuracy_score(y_val_global, pred_val_global)),
        "test_router_acc": float(accuracy_score(y_test_group, pred_test_group)),
        "test_end_to_end_acc": float(accuracy_score(y_test_global, pred_test_global)),
        "train_samples": int(len(train_samples)),
        "val_samples": int(len(val_samples)),
        "test_samples": int(len(test_samples)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hierarchical WLASL benchmark with router + group experts.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--json-path", default="")
    ap.add_argument("--class-counts", type=int, nargs="+", default=[10, 12, 14, 16, 20])
    ap.add_argument("--group-counts", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--candidate-count", type=int, default=20)
    ap.add_argument("--min-train", type=int, default=6)
    ap.add_argument("--min-val", type=int, default=1)
    ap.add_argument("--min-test", type=int, default=1)
    ap.add_argument("--router-model", choices=["lr", "svm", "rf"], default="lr")
    ap.add_argument("--expert-model", choices=["lr", "svm", "rf"], default="lr")
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--sample-frames", type=int, default=16)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="wlasl_hierarchical_benchmark")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    json_path = Path(args.json_path) if args.json_path else data_root / "wlasl_repo" / "start_kit" / "WLASL_v0.3.freq_desc.json"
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
    print(f"[candidates] {candidates}", flush=True)

    max_class_count = max(int(x) for x in args.class_counts)
    labels_pool = candidates[:max_class_count]
    pooled_samples = _select_samples_by_labels(all_samples, labels_pool)
    feat_bank = _build_feature_bank(
        samples=pooled_samples,
        sequence_length=args.sequence_length,
        input_size=args.input_size,
        sample_frames=args.sample_frames,
    )

    rows: list[dict[str, Any]] = []
    for class_count in args.class_counts:
        labels = candidates[: int(class_count)]
        subset_samples = _select_samples_by_labels(all_samples, labels)
        flat_mean, flat_rows = _flat_cv_eval(
            samples=subset_samples,
            labels=labels,
            feat_bank=feat_bank,
            model_name=args.expert_model,
            folds=args.cv_folds,
            seed=args.seed,
        )
        print(f"[flat] classes={class_count} mean_acc={flat_mean:.4f}", flush=True)
        for group_count in args.group_counts:
            if int(group_count) >= int(class_count):
                continue
            hier = _hierarchical_cv_eval(
                samples=subset_samples,
                labels=labels,
                feat_bank=feat_bank,
                router_model_name=args.router_model,
                expert_model_name=args.expert_model,
                n_groups=int(group_count),
                folds=args.cv_folds,
                seed=args.seed,
            )
            official = _official_hier_eval(
                samples=subset_samples,
                labels=labels,
                feat_bank=feat_bank,
                router_model_name=args.router_model,
                expert_model_name=args.expert_model,
                n_groups=int(group_count),
                seed=args.seed,
            )
            row = {
                "class_count": int(class_count),
                "group_count": int(group_count),
                "labels": labels,
                "flat_cv_mean_acc": flat_mean,
                "flat_cv_fold_results": flat_rows,
                "router_model": args.router_model,
                "expert_model": args.expert_model,
                "router_cv_mean_acc": hier["router_mean_acc"],
                "oracle_expert_cv_mean_acc": hier["oracle_expert_mean_acc"],
                "end_to_end_cv_mean_acc": hier["end_to_end_mean_acc"],
                "hier_fold_results": hier["fold_results"],
                "official_split": official,
            }
            rows.append(row)
            print(
                f"[hier] classes={class_count} groups={group_count} "
                f"router={hier['router_mean_acc']:.4f} "
                f"oracle={hier['oracle_expert_mean_acc']:.4f} "
                f"end2end={hier['end_to_end_mean_acc']:.4f}",
                flush=True,
            )

    rows.sort(key=lambda r: (float(r["end_to_end_cv_mean_acc"]), float(r["flat_cv_mean_acc"])), reverse=True)
    out = {
        "run_name": args.run_name,
        "candidates": candidates,
        "router_model": args.router_model,
        "expert_model": args.expert_model,
        "sequence_length": int(args.sequence_length),
        "input_size": int(args.input_size),
        "sample_frames": int(args.sample_frames),
        "cv_folds": int(args.cv_folds),
        "seed": int(args.seed),
        "results": rows,
    }
    out_path = _ROOT / "artifacts" / "reports" / "gesture" / f"{args.run_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[report] {out_path}")
    if rows:
        print("[best]")
        print(json.dumps(rows[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
