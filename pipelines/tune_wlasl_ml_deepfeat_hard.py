from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402
from pipelines.run_wlasl_ml_deepfeat import _build_backbone, _extract_video_feature  # noqa: E402


def _build_xy(ds: WLASLDataset, backbone: torch.nn.Module, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(len(ds)):
        it = ds[i]
        xs.append(_extract_video_feature(it["frames"], backbone, sample_frames=sample_frames))
        ys.append(int(it["target"].item()))
    return np.stack(xs), np.array(ys, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard tuning for WLASL deep-feature ML.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--top-k-classes", type=int, default=6)
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    run_name = args.run_name.strip() or f"wlasl{args.top_k_classes}_deepfeat_hard"
    out = _ROOT / "artifacts" / "reports" / "gesture" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, _ = _build_backbone(device)
    train_ds = WLASLDataset(
        data_root=args.data_root,
        split="train",
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=24,
        input_size=224,
        max_samples=4000,
        augment=False,
    )
    val_ds = WLASLDataset(
        data_root=args.data_root,
        split="val",
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=24,
        input_size=224,
        max_samples=1000,
        augment=False,
    )
    print(f"[data] topk={args.top_k_classes} train={len(train_ds)} val={len(val_ds)}")

    rows: list[dict] = []
    best = {"acc": -1.0}

    for sf in [8, 12, 16, 24]:
        xtr, ytr = _build_xy(train_ds, backbone, sf)
        xva, yva = _build_xy(val_ds, backbone, sf)
        n_cls = int(len(np.unique(ytr)))
        print(f"[feat] sf={sf} dim={xtr.shape[1]} classes={n_cls}")

        # Logistic Regression
        lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=6000))])
        p = lr.fit(xtr, ytr).predict(xva)
        acc = float(accuracy_score(yva, p))
        row = {"model": "lr", "sf": sf, "acc": acc}
        rows.append(row)
        if acc > best["acc"]:
            best = row

        # SVM RBF (small-sample often strong)
        for c in [1.0, 3.0, 10.0]:
            for gamma in ["scale", 0.01, 0.05]:
                svm = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", SVC(C=c, gamma=gamma, kernel="rbf")),
                    ]
                )
                p = svm.fit(xtr, ytr).predict(xva)
                acc = float(accuracy_score(yva, p))
                row = {"model": "svm_rbf", "sf": sf, "C": c, "gamma": gamma, "acc": acc}
                rows.append(row)
                if acc > best["acc"]:
                    best = row

        # KNN
        for k in [1, 3, 5]:
            knn = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=k, weights="distance"))])
            p = knn.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "knn", "sf": sf, "k": k, "acc": acc}
            rows.append(row)
            if acc > best["acc"]:
                best = row

        # Tree models
        for seed in [1, 7, 13, 21, 42, 77]:
            rf = RandomForestClassifier(
                n_estimators=2000,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                max_features="sqrt",
            )
            p = rf.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "rf", "sf": sf, "seed": seed, "acc": acc}
            rows.append(row)
            if acc > best["acc"]:
                best = row

            et = ExtraTreesClassifier(
                n_estimators=2000,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced",
                max_features="sqrt",
            )
            p = et.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "extra_trees", "sf": sf, "seed": seed, "acc": acc}
            rows.append(row)
            if acc > best["acc"]:
                best = row

            xgb = XGBClassifier(
                n_estimators=1200,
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
            row = {"model": "xgb", "sf": sf, "seed": seed, "acc": acc}
            rows.append(row)
            if acc > best["acc"]:
                best = row

        # Soft voting with diverse base learners
        for seed in [1, 21, 42]:
            est = [
                ("lr", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=6000))])),
                ("svm", Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, gamma="scale", probability=True))])),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=1200,
                        random_state=seed,
                        n_jobs=-1,
                        class_weight="balanced_subsample",
                    ),
                ),
                (
                    "xgb",
                    XGBClassifier(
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
                    ),
                ),
            ]
            vote = VotingClassifier(estimators=est, voting="soft", n_jobs=-1)
            p = vote.fit(xtr, ytr).predict(xva)
            acc = float(accuracy_score(yva, p))
            row = {"model": "soft_vote_mix", "sf": sf, "seed": seed, "acc": acc}
            rows.append(row)
            if acc > best["acc"]:
                best = row

    rows.sort(key=lambda r: float(r["acc"]), reverse=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[best]", best)
    print("[top10]")
    for r in rows[:10]:
        print(r)
    print("[report]", out)


if __name__ == "__main__":
    main()
