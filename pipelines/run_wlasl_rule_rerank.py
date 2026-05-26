from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402
from pipelines.tune_wlasl_holistic_models import _cache_path  # noqa: E402


def _load_split(ds: WLASLDataset, feature_spec: str, sample_frames: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    parts = [x.strip() for x in str(feature_spec).split("+") if x.strip()]
    xs: list[np.ndarray] = []
    ys: list[int] = []
    vids: list[str] = []
    for row in ds.samples:
        mats: list[np.ndarray] = []
        video_id = str(row["video_id"])
        for part in parts:
            path = _cache_path(part, video_id, sample_frames, ds.input_size)
            if not path.is_file():
                raise FileNotFoundError(f"Missing cached feature: {path}")
            mats.append(np.load(path).astype(np.float32))
        xs.append(np.concatenate(mats, axis=0))
        ys.append(int(row["target"]))
        vids.append(video_id)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), vids


def _make_models(seed: int) -> dict[str, tuple[str, object]]:
    return {
        "main": (
            "holisticfocusv2",
            RandomForestClassifier(
                n_estimators=1200,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                max_features="sqrt",
            ),
        ),
        "alt1": (
            "deep+holisticfocusv2",
            RandomForestClassifier(
                n_estimators=1600,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                max_features="sqrt",
                min_samples_leaf=2,
                bootstrap=False,
            ),
        ),
        "alt2": (
            "deep+holisticfocusv2+holisticfocus",
            RandomForestClassifier(
                n_estimators=1600,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                max_features="sqrt",
                min_samples_leaf=2,
                bootstrap=False,
            ),
        ),
        "lr": (
            "holisticfocusv2",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=6000))]),
        ),
        "old": (
            "holisticfocus",
            RandomForestClassifier(
                n_estimators=1600,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                max_features="sqrt",
                min_samples_leaf=2,
                bootstrap=False,
            ),
        ),
    }


def _fit_split(
    model_defs: dict[str, tuple[str, object]],
    train_sets: list[WLASLDataset],
    eval_set: WLASLDataset,
    sample_frames: int,
) -> tuple[dict[str, dict[str, Any]], np.ndarray, list[str]]:
    loaded: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, list[str]]] = {}

    def _get(ds: WLASLDataset, spec: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        key = (ds.split, spec)
        if key not in loaded:
            loaded[key] = _load_split(ds, spec, sample_frames)
        return loaded[key]

    out: dict[str, dict[str, Any]] = {}
    y_eval: np.ndarray | None = None
    vids: list[str] | None = None
    for name, (spec, model) in model_defs.items():
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        for ds in train_sets:
            x, y, _ = _get(ds, spec)
            x_parts.append(x)
            y_parts.append(y)
        x_train = np.concatenate(x_parts, axis=0)
        y_train = np.concatenate(y_parts, axis=0)
        x_eval, y_curr, vids_curr = _get(eval_set, spec)
        if y_eval is None:
            y_eval = y_curr
            vids = vids_curr
        model.fit(x_train, y_train)
        pred = np.asarray(model.predict(x_eval), dtype=np.int64)
        proba = np.asarray(model.predict_proba(x_eval), dtype=np.float32)
        top2 = np.argsort(-proba, axis=1)[:, :2]
        top3 = np.argsort(-proba, axis=1)[:, :3]
        margin = proba[np.arange(len(pred)), top2[:, 0]] - proba[np.arange(len(pred)), top2[:, 1]]
        out[name] = {
            "feature_spec": spec,
            "pred": pred,
            "proba": proba,
            "top2": top2,
            "top3": top3,
            "margin": margin.astype(np.float32),
            "acc": float(accuracy_score(y_curr, pred)),
        }
    assert y_eval is not None and vids is not None
    return out, y_eval, vids


def _corrected_class_filter(
    val_res: dict[str, dict[str, Any]],
    y_val: np.ndarray,
    target_model: str,
) -> list[int]:
    corrected = sorted(
        {
            int(val_res[target_model]["pred"][i])
            for i, (yt, p_main, p_target) in enumerate(
                zip(y_val, val_res["main"]["pred"], val_res[target_model]["pred"], strict=False)
            )
            if int(p_main) != int(yt) and int(p_target) == int(yt)
        }
    )
    return corrected


def _apply_rule(
    res: dict[str, dict[str, Any]],
    y_true: np.ndarray,
    *,
    target_model: str,
    margin_max: float,
    target_conf_min: float,
    topk: int,
    require_alt_agree: bool,
    class_filter: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    pred_main = np.asarray(res["main"]["pred"], dtype=np.int64)
    pred_target = np.asarray(res[target_model]["pred"], dtype=np.int64)
    target_conf = np.asarray(res[target_model]["proba"], dtype=np.float32)[np.arange(len(y_true)), pred_target]
    cond = np.asarray(res["main"]["margin"], dtype=np.float32) <= float(margin_max)
    cond &= target_conf >= float(target_conf_min)
    if require_alt_agree:
        cond &= np.asarray(res["alt1"]["pred"], dtype=np.int64) == np.asarray(res["alt2"]["pred"], dtype=np.int64)
    if int(topk) == 2:
        cond &= np.array([pred_target[i] in set(res["main"]["top2"][i]) for i in range(len(y_true))], dtype=bool)
    else:
        cond &= np.array([pred_target[i] in set(res["main"]["top3"][i]) for i in range(len(y_true))], dtype=bool)
    if class_filter:
        cls = set(int(x) for x in class_filter)
        cond &= np.array(
            [(int(pred_main[i]) in cls) or (int(pred_target[i]) in cls) for i in range(len(y_true))],
            dtype=bool,
        )
    final = pred_main.copy()
    final[cond] = pred_target[cond]
    return final, cond


def main() -> None:
    ap = argparse.ArgumentParser(description="Rule-based rerank on cached WLASL feature-model predictions.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--json-path", default="")
    ap.add_argument("--top-k-classes", type=int, default=30)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--sample-frames", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preset", choices=["search", "lr_gate"], default="search")
    ap.add_argument("--run-name", default="wlasl_rule_rerank")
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
    labels = [train_ds.idx_to_label[i] for i in range(len(train_ds.idx_to_label))]

    model_defs = _make_models(args.seed)
    val_res, y_val, vids_val = _fit_split(model_defs, [train_ds], val_ds, args.sample_frames)
    test_res, y_test, vids_test = _fit_split(model_defs, [train_ds, val_ds], test_ds, args.sample_frames)

    best: dict[str, Any] | None = None
    if args.preset == "lr_gate":
        class_filter = _corrected_class_filter(val_res, y_val, "lr")
        best = {
            "target_model": "lr",
            "margin_max": 0.04,
            "target_conf_min": 0.35,
            "topk": 3,
            "require_alt_agree": True,
            "class_filter": class_filter,
            "class_filter_labels": [labels[i] for i in class_filter],
        }
        val_pred, val_mask = _apply_rule(
            val_res,
            y_val,
            target_model=str(best["target_model"]),
            margin_max=float(best["margin_max"]),
            target_conf_min=float(best["target_conf_min"]),
            topk=int(best["topk"]),
            require_alt_agree=bool(best["require_alt_agree"]),
            class_filter=list(best["class_filter"]),
        )
        best["val_top1"] = float(accuracy_score(y_val, val_pred))
        best["val_switched"] = int(val_mask.sum())
    else:
        thresholds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10]
        confs = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
        topks = [2, 3]
        for target_model in ["lr", "alt1", "alt2", "old"]:
            class_filter = _corrected_class_filter(val_res, y_val, target_model)
            for margin_max in thresholds:
                for target_conf_min in confs:
                    for topk in topks:
                        for require_alt_agree in [False, True]:
                            val_pred, val_mask = _apply_rule(
                                val_res,
                                y_val,
                                target_model=target_model,
                                margin_max=margin_max,
                                target_conf_min=target_conf_min,
                                topk=topk,
                                require_alt_agree=require_alt_agree,
                                class_filter=class_filter,
                            )
                            val_acc = float(accuracy_score(y_val, val_pred))
                            item = {
                                "target_model": target_model,
                                "margin_max": float(margin_max),
                                "target_conf_min": float(target_conf_min),
                                "topk": int(topk),
                                "require_alt_agree": bool(require_alt_agree),
                                "class_filter": class_filter,
                                "class_filter_labels": [labels[i] for i in class_filter],
                                "val_top1": val_acc,
                                "val_switched": int(val_mask.sum()),
                            }
                            if best is None or (
                                val_acc > float(best["val_top1"]) or (
                                    val_acc == float(best["val_top1"]) and int(val_mask.sum()) < int(best["val_switched"])
                                )
                            ):
                                best = item

    if best is None:
        raise RuntimeError("Failed to select a rerank rule.")

    val_pred, val_mask = _apply_rule(val_res, y_val, **{k: best[k] for k in ["target_model", "margin_max", "target_conf_min", "topk", "require_alt_agree", "class_filter"]})
    test_pred, test_mask = _apply_rule(test_res, y_test, **{k: best[k] for k in ["target_model", "margin_max", "target_conf_min", "topk", "require_alt_agree", "class_filter"]})

    def _switch_rows(
        res: dict[str, dict[str, Any]],
        y_true: np.ndarray,
        vids: list[str],
        mask: np.ndarray,
        final_pred: np.ndarray,
        target_model: str,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in np.where(mask)[0]:
            rows.append(
                {
                    "index": int(idx),
                    "video_id": vids[int(idx)],
                    "true_label": labels[int(y_true[int(idx)])],
                    "main_pred": labels[int(res["main"]["pred"][int(idx)])],
                    "target_pred": labels[int(res[target_model]["pred"][int(idx)])],
                    "final_pred": labels[int(final_pred[int(idx)])],
                    "main_margin": float(res["main"]["margin"][int(idx)]),
                    "correct_after": bool(int(final_pred[int(idx)]) == int(y_true[int(idx)])),
                }
            )
        return rows

    out = {
        "run_name": args.run_name,
        "top_k_classes": int(args.top_k_classes),
        "json_path": os.environ.get("WLASL_JSON", ""),
        "counts": {
            "train": int(len(train_ds)),
            "val": int(len(val_ds)),
            "test": int(len(test_ds)),
        },
        "base_models": {
            name: {
                "feature_spec": str(res["feature_spec"]),
                "val_top1": float(val_res[name]["acc"]),
                "test_top1": float(test_res[name]["acc"]),
            }
            for name, res in test_res.items()
        },
        "selected_rule": best,
        "main_val_top1": float(val_res["main"]["acc"]),
        "main_test_top1": float(test_res["main"]["acc"]),
        "rerank_val_top1": float(accuracy_score(y_val, val_pred)),
        "rerank_test_top1": float(accuracy_score(y_test, test_pred)),
        "val_switched": int(val_mask.sum()),
        "test_switched": int(test_mask.sum()),
        "val_switched_rows": _switch_rows(val_res, y_val, vids_val, val_mask, val_pred, str(best["target_model"])),
        "test_switched_rows": _switch_rows(test_res, y_test, vids_test, test_mask, test_pred, str(best["target_model"])),
    }

    out_path = _ROOT / "artifacts" / "reports" / "gesture" / f"{args.run_name}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"[report] {out_path}")


if __name__ == "__main__":
    main()
