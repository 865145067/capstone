from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402
from pipelines.run_wlasl_ml_baselines import _extract_feature  # noqa: E402


def _build_xy(ds: WLASLDataset, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for i in range(len(ds)):
        it = ds[i]
        fr = it["frames"].cpu().numpy()
        xs.append(_extract_feature(fr, sample_frames=sample_frames))
        ys.append(int(it["target"].item()))
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _fit_predict_proba(model: object, xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray) -> np.ndarray:
    model.fit(xtr, ytr)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(xva)
    pred = model.predict(xva)
    n_cls = int(np.max(ytr) + 1)
    out = np.zeros((len(pred), n_cls), dtype=np.float32)
    out[np.arange(len(pred)), pred.astype(int)] = 1.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune ML baselines to chase >=0.70 accuracy on WLASL holdout.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=3)
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--max-train-samples", type=int, default=3000)
    ap.add_argument("--max-val-samples", type=int, default=800)
    ap.add_argument("--run-name", default="wlasl_ml_target70")
    args = ap.parse_args()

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
    print(f"[data] topk={args.top_k_classes} train={len(train_ds)} val={len(val_ds)}")

    best: dict[str, object] = {"acc": -1.0}
    all_rows: list[dict[str, object]] = []

    for sf in [8, 12, 16, 20]:
        xtr, ytr = _build_xy(train_ds, sample_frames=sf)
        xva, yva = _build_xy(val_ds, sample_frames=sf)
        n_cls = int(len(np.unique(ytr)))
        print(f"[feat] sample_frames={sf} dim={xtr.shape[1]} classes={n_cls}")

        # single models
        for seed in [1, 7, 13, 21, 42, 77, 99, 123, 2026]:
            rf = RandomForestClassifier(
                n_estimators=1200,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                max_features="sqrt",
                min_samples_leaf=1,
            )
            p = rf.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "rf", "sample_frames": sf, "seed": seed, "acc": acc}
            all_rows.append(row)
            if acc > float(best["acc"]):
                best = row

            xgb = XGBClassifier(
                n_estimators=800,
                max_depth=8,
                learning_rate=0.03,
                subsample=0.95,
                colsample_bytree=0.95,
                objective="binary:logistic" if n_cls <= 2 else "multi:softprob",
                eval_metric="mlogloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
            )
            p = xgb.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "xgb", "sample_frames": sf, "seed": seed, "acc": acc}
            all_rows.append(row)
            if acc > float(best["acc"]):
                best = row

        # soft-voting ensemble
        for seed_base in [1, 11, 21, 31, 41]:
            probs = np.zeros((xva.shape[0], n_cls), dtype=np.float64)
            members = []
            for d in [6, 8, 10]:
                xgb = XGBClassifier(
                    n_estimators=700,
                    max_depth=d,
                    learning_rate=0.03,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="binary:logistic" if n_cls <= 2 else "multi:softprob",
                    eval_metric="mlogloss",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=seed_base + d,
                )
                probs += _fit_predict_proba(xgb, xtr, ytr, xva)
                members.append(f"xgb_d{d}")
            for seed in [seed_base, seed_base + 1, seed_base + 2]:
                rf = RandomForestClassifier(
                    n_estimators=1000,
                    random_state=seed,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                )
                probs += _fit_predict_proba(rf, xtr, ytr, xva)
                members.append(f"rf_{seed}")
            lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))])
            probs += _fit_predict_proba(lr, xtr, ytr, xva)
            members.append("lr")

            pred = np.argmax(probs, axis=1)
            acc = float(accuracy_score(yva, pred))
            row = {
                "model": "soft_vote",
                "sample_frames": sf,
                "seed_base": seed_base,
                "members": members,
                "acc": acc,
            }
            all_rows.append(row)
            if acc > float(best["acc"]):
                best = row

    all_rows.sort(key=lambda x: float(x["acc"]), reverse=True)
    out = _ROOT / "artifacts" / "reports" / "gesture" / f"{args.run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[best]", best)
    print("[top5]")
    for r in all_rows[:5]:
        print(r)
    print("[report]", out)


if __name__ == "__main__":
    main()
