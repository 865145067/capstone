from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import cv2
from matplotlib import patches
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402
from services.wlasl_rule_rerank_service import WlaslRuleRerankService  # noqa: E402


ARTIFACTS = ROOT / "artifacts" / "reports" / "gesture"
OUT_ROOT = ROOT / "paper" / "overleaf_thesis"
FIG_DIR = OUT_ROOT / "figures"
TABLE_DIR = OUT_ROOT / "tables"
DATA_DIR = OUT_ROOT / "data"


@dataclass
class StagePoint:
    stage: str
    val: float
    test: float


def _load_json(name: str) -> dict:
    path = ARTIFACTS / name
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(x: float) -> float:
    return round(float(x) * 100.0, 2)


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _system_overview_figure() -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    colors = {
        "input": "#d8f3dc",
        "process": "#fdecc8",
        "model": "#dbeafe",
        "output": "#fce7f3",
        "platform": "#ede9fe",
    }

    def box(x: float, y: float, w: float, h: float, text: str, fc: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.03,rounding_size=0.16",
            linewidth=1.6,
            edgecolor="#334155",
            facecolor=fc,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, weight="bold")

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#334155"),
        )

    box(0.6, 7.2, 2.2, 1.1, "Speech Input", colors["input"])
    box(0.6, 4.6, 2.2, 1.1, "Gesture Input", colors["input"])
    box(0.6, 2.0, 2.2, 1.1, "Text Input", colors["input"])

    box(3.7, 7.2, 2.8, 1.1, "Whisper ASR", colors["model"])
    box(3.7, 4.6, 3.2, 1.1, "WLASL30 Gesture\nRecognizer", colors["model"])
    box(3.7, 2.0, 3.2, 1.1, "Retrieval-based\nGesture Renderer", colors["model"])

    box(7.6, 6.3, 2.8, 1.3, "Multimodal Router\n(FastAPI)", colors["process"])
    box(7.6, 3.0, 2.8, 1.3, "TTS / Retrieval /\nFallback Services", colors["process"])

    box(11.1, 7.2, 2.2, 1.1, "Text Output", colors["output"])
    box(11.1, 4.6, 2.2, 1.1, "Speech Output", colors["output"])
    box(11.1, 2.0, 2.2, 1.1, "Gesture Video", colors["output"])

    box(4.8, 8.8, 4.3, 0.8, "Gradio Demo + Swagger API", colors["platform"])

    arrow(2.8, 7.75, 3.7, 7.75)
    arrow(2.8, 5.15, 3.7, 5.15)
    arrow(2.8, 2.55, 3.7, 2.55)

    arrow(6.5, 7.75, 7.6, 6.95)
    arrow(6.9, 5.15, 7.6, 4.95)
    arrow(6.9, 2.55, 7.6, 3.65)

    arrow(10.4, 6.95, 11.1, 7.75)
    arrow(10.4, 4.95, 11.1, 5.15)
    arrow(10.4, 3.65, 11.1, 2.55)

    ax.text(
        7.0,
        0.7,
        "System view used in the deployed prototype: speech to text, gesture to text/speech, and text to gesture retrieval.",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#475569",
    )
    _save(fig, "system_overview")


def _gesture_pipeline_figure() -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5)
    ax.axis("off")

    fill = ["#dcfce7", "#dbeafe", "#fef3c7", "#fae8ff", "#ffe4e6", "#e2e8f0"]
    labels = [
        "Video Clip",
        "Uniform Frame\nSampling",
        "HolisticFocusV2\nLandmark Features",
        "Random Forest\nMain Classifier",
        "Confidence-aware\nRule Rerank",
        "Final Text /\nSpeech Output",
    ]

    x_positions = [0.5, 3.0, 5.8, 8.8, 11.6, 14.1]
    widths = [1.8, 2.0, 2.4, 2.0, 2.0, 1.8]
    for idx, (x, w, lab) in enumerate(zip(x_positions, widths, labels)):
        rect = patches.FancyBboxPatch(
            (x, 1.5),
            w,
            2.0,
            boxstyle="round,pad=0.03,rounding_size=0.14",
            linewidth=1.5,
            edgecolor="#1f2937",
            facecolor=fill[idx],
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, 2.5, lab, ha="center", va="center", fontsize=11, weight="bold")
        if idx < len(x_positions) - 1:
            ax.annotate(
                "",
                xy=(x_positions[idx + 1] - 0.1, 2.5),
                xytext=(x + w + 0.1, 2.5),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#334155"),
            )

    ax.text(
        8,
        0.55,
        "The final gesture-to-text method keeps the pipeline lightweight: task-aware landmark descriptors, tree classifier, and a small rerank stage for low-margin confusions.",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    _save(fig, "gesture_pipeline")


def _mainline_progression() -> list[StagePoint]:
    return [
        StagePoint("Deep\nbaseline", 30.14, 23.53),
        StagePoint("Pose /\nFusion", 32.88, 33.33),
        StagePoint("Holistic", 54.79, 54.90),
        StagePoint("Tuned\nHolistic", 58.90, 60.78),
        StagePoint("Holistic\nFocus", 58.90, 64.71),
        StagePoint("Holistic\nFocusV2", 58.90, 66.67),
        StagePoint("FocusV2 +\nRerank", 61.64, 70.59),
    ]


def _progression_figure() -> None:
    points = _mainline_progression()
    stages = [p.stage for p in points]
    val = [p.val for p in points]
    test = [p.test for p in points]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(stages))
    ax.plot(x, val, marker="o", lw=2.6, color="#2563eb", label="Validation Top-1")
    ax.plot(x, test, marker="s", lw=2.6, color="#dc2626", label="Test Top-1")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=10)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("WLASL30 Mainline Progression")
    ax.set_ylim(15, 78)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="upper left")
    for idx, value in enumerate(test):
        ax.text(idx, value + 1.1, f"{value:.2f}", ha="center", fontsize=9, color="#991b1b")
    _save(fig, "wlasl30_progression")


def _scale_figure() -> None:
    rows = [
        ("WLASL20", 32.35, 67.65, 70.59),
        ("WLASL30", 23.53, 54.90, 70.59),
        ("WLASL50", 17.07, 42.68, 45.12),
    ]
    df = pd.DataFrame(rows, columns=["Subset", "Deep baseline", "Holistic", "Best tuned"])
    melted = df.melt(id_vars="Subset", var_name="Method", value_name="Top-1")

    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    sns.barplot(data=melted, x="Subset", y="Top-1", hue="Method", palette=["#94a3b8", "#60a5fa", "#f59e0b"], ax=ax)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_xlabel("")
    ax.set_title("Accuracy Across Frequency-Ranked WLASL Subsets")
    ax.set_ylim(0, 80)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="upper right")
    for patch in ax.patches:
        height = patch.get_height()
        ax.annotate(f"{height:.2f}", (patch.get_x() + patch.get_width() / 2, height), ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    _save(fig, "subset_scale_comparison")


def _load_wlasl30_splits() -> tuple[WLASLDataset, WLASLDataset, WLASLDataset]:
    cfg = WlaslRuleRerankService()._settings()
    os.environ["WLASL_JSON"] = str(cfg["json_path"])
    common = dict(
        data_root=str(cfg["data_root"]),
        top_k=int(cfg["top_k_classes"]),
        return_frames=False,
        sequence_length=int(cfg["sequence_length"]),
        input_size=int(cfg["input_size"]),
    )
    train_ds = WLASLDataset(split="train", **common)
    val_ds = WLASLDataset(split="val", **common)
    test_ds = WLASLDataset(split="test", **common)
    return train_ds, val_ds, test_ds


def _class_distribution_figure() -> None:
    train_ds, val_ds, test_ds = _load_wlasl30_splits()
    labels = [train_ds.idx_to_label[i] for i in range(len(train_ds.idx_to_label))]
    rows = []
    for split_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        counts = pd.Series([row["label"] for row in ds.samples]).value_counts()
        for label in labels:
            rows.append({"label": label, "split": split_name, "count": int(counts.get(label, 0))})
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="label", columns="split", values="count").loc[labels]

    fig, ax = plt.subplots(figsize=(10.5, 9))
    pivot.plot(kind="barh", stacked=True, ax=ax, color=["#93c5fd", "#fde68a", "#fca5a5"])
    ax.set_title("WLASL30 Frequency-Desc Class Distribution")
    ax.set_xlabel("Number of samples")
    ax.set_ylabel("")
    ax.legend(frameon=False, loc="lower right")
    ax.invert_yaxis()
    _save(fig, "wlasl30_class_distribution")


def _rebuild_final_details() -> tuple[list[str], np.ndarray, np.ndarray, list[dict], np.ndarray]:
    service = WlaslRuleRerankService()
    settings = service._settings()
    os.environ["WLASL_JSON"] = str(settings["json_path"])

    common = dict(
        data_root=str(settings["data_root"]),
        top_k=int(settings["top_k_classes"]),
        return_frames=False,
        sequence_length=int(settings["sequence_length"]),
        input_size=int(settings["input_size"]),
    )
    train_ds = WLASLDataset(split="train", **common)
    val_ds = WLASLDataset(split="val", **common)
    test_ds = WLASLDataset(split="test", **common)
    labels = [train_ds.idx_to_label[i] for i in range(len(train_ds.idx_to_label))]

    model_defs = WlaslRuleRerankService._model_defs(seed=42)
    x_trainval_map: dict[str, np.ndarray] = {}
    x_test_map: dict[str, np.ndarray] = {}
    y_train, y_val, y_test = None, None, None

    for name, (spec, model) in model_defs.items():
        x_train, y_train = WlaslRuleRerankService._load_split(train_ds, spec, int(settings["sample_frames"]))
        x_val, y_val = WlaslRuleRerankService._load_split(val_ds, spec, int(settings["sample_frames"]))
        x_test, y_test = WlaslRuleRerankService._load_split(test_ds, spec, int(settings["sample_frames"]))
        x_trainval = np.concatenate([x_train, x_val], axis=0)
        yy_trainval = np.concatenate([y_train, y_val], axis=0)
        model.fit(x_trainval, yy_trainval)
        x_trainval_map[name] = x_trainval
        x_test_map[name] = x_test
        model_defs[name] = (spec, model)

    assert y_test is not None
    WlaslRuleRerankService._MODELS = model_defs
    WlaslRuleRerankService._LABELS = labels
    WlaslRuleRerankService._LABEL_TO_IDX = {label: i for i, label in enumerate(labels)}
    WlaslRuleRerankService._SETTINGS = settings.copy()
    WlaslRuleRerankService._SETTINGS["class_filter"] = [
        WlaslRuleRerankService._LABEL_TO_IDX[label]
        for label in settings["class_filter_labels"]
        if label in WlaslRuleRerankService._LABEL_TO_IDX
    ]

    preds = []
    main_prob_rows: list[np.ndarray] = []
    rows: list[dict] = []
    for idx in range(len(y_test)):
        pred_map: dict[str, int] = {}
        proba_map: dict[str, np.ndarray] = {}
        for name, (_, model) in model_defs.items():
            pred, proba = WlaslRuleRerankService._predict_one(model, x_test_map[name][idx])
            pred_map[name] = pred
            proba_map[name] = proba
        final_pred, switched = WlaslRuleRerankService._apply_rerank(pred_map["main"], proba_map["main"], pred_map, proba_map)
        preds.append(final_pred)
        main_prob_rows.append(proba_map["main"].astype(np.float32))
        top2 = np.argsort(-proba_map["main"])[:2]
        margin = float(proba_map["main"][top2[0]] - proba_map["main"][top2[1]])
        final_conf = (
            float(proba_map["main"][final_pred])
            if final_pred == int(pred_map["main"])
            else float(proba_map[str(settings["target_model"])][final_pred])
        )
        sample = test_ds.samples[idx]
        rows.append(
            {
                "index": idx,
                "video_id": str(sample["video_id"]),
                "video_path": str(sample["video_path"]),
                "true_label": labels[int(y_test[idx])],
                "main_label": labels[int(pred_map["main"])],
                "final_label": labels[int(final_pred)],
                "correct": bool(int(final_pred) == int(y_test[idx])),
                "switched": bool(switched),
                "final_conf": final_conf,
                "main_margin": margin,
            }
        )

    return (
        labels,
        np.asarray(y_test, dtype=np.int64),
        np.asarray(preds, dtype=np.int64),
        rows,
        np.stack(main_prob_rows, axis=0),
    )


def _rebuild_final_predictions() -> tuple[list[str], np.ndarray, np.ndarray]:
    labels, y_true, y_pred, _rows, _main_probs = _rebuild_final_details()
    return labels, y_true, y_pred


def _confusion_figures() -> None:
    labels, y_true, y_pred, rows, _main_probs = _rebuild_final_details()
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)), normalize="true")
    raw_cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)))

    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(cm, cmap="YlOrRd", ax=ax, cbar_kws={"label": "Normalized ratio"})
    ax.set_title("WLASL30 Final Model Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(labels)) + 0.5)
    ax.set_yticks(np.arange(len(labels)) + 0.5)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, rotation=0, fontsize=7)
    _save(fig, "wlasl30_final_confusion")

    pairs = []
    for i, src in enumerate(labels):
        for j, dst in enumerate(labels):
            if i == j:
                continue
            count = int(raw_cm[i, j])
            if count > 0:
                pairs.append({"pair": f"{src} -> {dst}", "count": count})
    pair_df = pd.DataFrame(pairs).sort_values(["count", "pair"], ascending=[False, True]).head(12)

    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    sns.barplot(data=pair_df, y="pair", x="count", hue="pair", dodge=False, palette="magma", legend=False, ax=ax)
    ax.set_title("Most Frequent Final Confusions on WLASL30 Test")
    ax.set_xlabel("Count")
    ax.set_ylabel("")
    _save(fig, "wlasl30_confusion_pairs")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"true": [labels[i] for i in y_true], "pred": [labels[i] for i in y_pred]}).to_csv(
        DATA_DIR / "wlasl30_final_predictions.csv", index=False
    )
    pd.DataFrame(rows).to_csv(DATA_DIR / "wlasl30_final_details.csv", index=False)


def _read_middle_frame(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target_idx = max(0, frame_count // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"cannot read frame: {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _qualitative_outputs_figure() -> None:
    _labels, _y_true, _y_pred, rows, _main_probs = _rebuild_final_details()
    corrected = [row for row in rows if row["correct"] and row["switched"]]
    stable = sorted(
        [row for row in rows if row["correct"] and not row["switched"]],
        key=lambda x: (x["final_conf"], -x["main_margin"]),
        reverse=True,
    )
    chosen = corrected[:2]
    seen = {row["true_label"] for row in chosen}
    for row in stable:
        if row["true_label"] not in seen:
            chosen.append(row)
            seen.add(row["true_label"])
        if len(chosen) >= 4:
            break
    chosen = chosen[:4]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.6))
    axes = axes.ravel()
    for ax, row in zip(axes, chosen):
        frame = _read_middle_frame(row["video_path"])
        ax.imshow(frame)
        ax.axis("off")
        header = "Deployed WLASL30 branch: rerank-corrected case" if row["switched"] else "Deployed WLASL30 branch: stable correct case"
        ax.add_patch(patches.Rectangle((0, 0.92), 1, 0.08, transform=ax.transAxes, color="#1f2937", zorder=3))
        ax.text(0.02, 0.96, header, transform=ax.transAxes, color="white", fontsize=9, va="center", ha="left", zorder=4)
        ax.text(
            0.03,
            0.06,
            f"pred {row['final_label']} | true {row['true_label']}",
            transform=ax.transAxes,
            fontsize=10,
            color="white",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f766e", edgecolor="none", alpha=0.92),
        )
        ax.text(
            0.97,
            0.06,
            f"conf {row['final_conf']:.2f}",
            transform=ax.transAxes,
            fontsize=9,
            color="white",
            ha="right",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#2563eb", edgecolor="none", alpha=0.90),
        )
    for ax in axes[len(chosen):]:
        ax.axis("off")
    _save(fig, "wlasl30_qualitative_outputs")


def _distribution_and_recall_figure() -> None:
    train_ds, val_ds, test_ds = _load_wlasl30_splits()
    labels, y_true, y_pred, _rows, _main_probs = _rebuild_final_details()
    raw_cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)))
    per_class_recall = raw_cm.diagonal() / np.maximum(raw_cm.sum(axis=1), 1)

    rows = []
    for split_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        counts = pd.Series([row["label"] for row in ds.samples]).value_counts()
        for label in labels:
            rows.append({"label": label, "split": split_name, "count": int(counts.get(label, 0))})
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="label", columns="split", values="count").loc[labels]

    perf_df = pd.DataFrame({"label": labels, "recall": per_class_recall})
    perf_df = perf_df.sort_values("recall", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 8.8), gridspec_kw={"width_ratios": [1.1, 0.9]})
    pivot.plot(kind="barh", stacked=True, ax=axes[0], color=["#93c5fd", "#fde68a", "#fca5a5"])
    axes[0].set_title("WLASL30 Split Composition")
    axes[0].set_xlabel("Samples")
    axes[0].set_ylabel("")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].invert_yaxis()

    sns.barplot(data=perf_df, y="label", x="recall", hue="label", dodge=False, palette="viridis", legend=False, ax=axes[1])
    axes[1].set_title("Per-class Test Recall")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("")
    axes[1].set_xlim(0, 1.0)
    axes[1].grid(axis="x", alpha=0.25, linestyle="--")
    _save(fig, "wlasl30_distribution_and_recall")


def _pr_curve_figure() -> None:
    labels, y_true, _y_pred, rows, main_probs = _rebuild_final_details()
    n_classes = len(labels)
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))
    raw_cm = confusion_matrix(y_true, np.argmax(main_probs, axis=1), labels=np.arange(n_classes))
    recalls = raw_cm.diagonal() / np.maximum(raw_cm.sum(axis=1), 1)

    ap_scores = []
    precision_curves: list[tuple[np.ndarray, np.ndarray]] = []
    valid = []
    for idx in range(n_classes):
        positives = int(y_bin[:, idx].sum())
        if positives == 0:
            ap_scores.append(0.0)
            continue
        precision, recall, _ = precision_recall_curve(y_bin[:, idx], main_probs[:, idx])
        ap = float(average_precision_score(y_bin[:, idx], main_probs[:, idx]))
        ap_scores.append(ap)
        precision_curves.append((precision, recall))
        valid.append(idx)

    precision_micro, recall_micro, _ = precision_recall_curve(y_bin.ravel(), main_probs.ravel())
    ap_micro = float(average_precision_score(y_bin, main_probs, average="micro"))
    ap_macro = float(np.mean([ap_scores[idx] for idx in valid])) if valid else 0.0

    recall_grid = np.linspace(0.0, 1.0, 200)
    interp_curves = []
    for idx in valid:
        precision_i, recall_i, _ = precision_recall_curve(y_bin[:, idx], main_probs[:, idx])
        # recall from sklearn is ascending; use interpolation on a common grid
        interp = np.interp(recall_grid, recall_i, precision_i)
        interp_curves.append(interp)
    precision_macro = np.mean(np.vstack(interp_curves), axis=0) if interp_curves else np.zeros_like(recall_grid)

    main_pred = np.argmax(main_probs, axis=1)
    max_conf = np.max(main_probs, axis=1)
    correct_mask = main_pred == y_true
    margin_vals = np.partition(main_probs, -2, axis=1)[:, -1] - np.partition(main_probs, -2, axis=1)[:, -2]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), gridspec_kw={"width_ratios": [1.05, 0.95]})

    axes[0].plot(recall_micro, precision_micro, lw=2.8, color="#1d4ed8", label=f"micro-average AP={ap_micro:.2f}")
    axes[0].plot(recall_grid, precision_macro, lw=2.4, color="#ea580c", linestyle="--", label=f"macro-average AP={ap_macro:.2f}")
    axes[0].set_title("Model-Level Precision-Recall")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.25, linestyle="--")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)

    conf_df = pd.DataFrame(
        {
            "confidence": max_conf,
            "margin": margin_vals,
            "outcome": np.where(correct_mask, "Correct", "Incorrect"),
        }
    )
    sns.histplot(
        data=conf_df,
        x="confidence",
        hue="outcome",
        bins=12,
        multiple="layer",
        stat="density",
        common_norm=False,
        palette={"Correct": "#16a34a", "Incorrect": "#dc2626"},
        alpha=0.38,
        edgecolor="white",
        ax=axes[1],
    )
    axes[1].set_title("Prediction Confidence by Outcome")
    axes[1].set_xlabel("Maximum class probability")
    axes[1].set_ylabel("Density")
    axes[1].grid(alpha=0.22, linestyle="--")
    axes[1].text(
        0.02,
        0.96,
        f"mean margin (correct) = {conf_df.loc[correct_mask, 'margin'].mean():.3f}\nmean margin (incorrect) = {conf_df.loc[~correct_mask, 'margin'].mean():.3f}",
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
    )
    _save(fig, "wlasl30_pr_curves")

    pr_rows = [
        {"label": labels[idx], "average_precision": round(ap_scores[idx], 4), "test_recall": round(float(recalls[idx]), 4)}
        for idx in valid
    ]
    pd.DataFrame(pr_rows).sort_values(["average_precision", "label"], ascending=[False, True]).to_csv(
        DATA_DIR / "wlasl30_pr_summary.csv", index=False
    )


def _generated_tables() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    progress = pd.DataFrame(
        [{"Stage": p.stage.replace("\n", " "), "Val": p.val, "Test": p.test} for p in _mainline_progression()]
    )
    progress.to_csv(DATA_DIR / "wlasl30_progression.csv", index=False)
    _write_text(
        TABLE_DIR / "wlasl30_progression_table.tex",
        progress.to_latex(index=False, float_format=lambda x: f"{x:.2f}", escape=False),
    )

    scale = pd.DataFrame(
        [
            {"Subset": "WLASL20", "Deep baseline": 32.35, "Holistic": 67.65, "Best tuned": 70.59},
            {"Subset": "WLASL30", "Deep baseline": 23.53, "Holistic": 54.90, "Best tuned": 70.59},
            {"Subset": "WLASL50", "Deep baseline": 17.07, "Holistic": 42.68, "Best tuned": 45.12},
        ]
    )
    scale.to_csv(DATA_DIR / "subset_scale.csv", index=False)
    _write_text(
        TABLE_DIR / "subset_scale_table.tex",
        scale.to_latex(index=False, float_format=lambda x: f"{x:.2f}", escape=False),
    )

    rerank = _load_json("wlasl30_rule_rerank_lrgate_v1.json")
    rerank_rows = []
    for row in rerank["test_switched_rows"]:
        rerank_rows.append(
            {
                "Video ID": row["video_id"],
                "True": row["true_label"],
                "Main": row["main_pred"],
                "Rerank": row["final_pred"],
                "Correct after": "Yes" if row["correct_after"] else "No",
            }
        )
    rerank_df = pd.DataFrame(rerank_rows)
    rerank_df.to_csv(DATA_DIR / "rerank_switches.csv", index=False)
    _write_text(
        TABLE_DIR / "rerank_switches_table.tex",
        rerank_df.to_latex(index=False, escape=False),
    )


def _summary_json() -> None:
    data = {
        "title": "Resource-Constrained Multimodal Speech-Gesture Communication System",
        "final_benchmark": {
            "subset": "WLASL30 freq-desc",
            "train": 301,
            "val": 73,
            "test": 51,
            "method": "HolisticFocusV2 + confidence-aware rerank",
            "val_top1": 61.64,
            "test_top1": 70.59,
        },
        "auxiliary_results": {
            "wlasl20_best_test": 70.59,
            "wlasl50_best_test": 45.12,
        },
    }
    _write_text(DATA_DIR / "thesis_summary.json", json.dumps(data, ensure_ascii=False, indent=2))


def main() -> None:
    sns.set_theme(style="whitegrid", font_scale=1.0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _system_overview_figure()
    _gesture_pipeline_figure()
    _progression_figure()
    _scale_figure()
    _class_distribution_figure()
    _distribution_and_recall_figure()
    _pr_curve_figure()
    _confusion_figures()
    _qualitative_outputs_figure()
    _generated_tables()
    _summary_json()
    print(f"Generated thesis assets under: {OUT_ROOT}")


if __name__ == "__main__":
    main()
