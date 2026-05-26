from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_confusion(csv_path: Path) -> tuple[list[str], np.ndarray]:
    counts_by_gt: dict[str, Counter[str]] = defaultdict(Counter)
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt = row["gt"]
            pred = row["pred"]
            cnt = int(row["count"])
            counts_by_gt[gt][pred] += cnt

    labels = sorted(counts_by_gt.keys())
    idx = {l: i for i, l in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=np.float32)
    for gt, c in counts_by_gt.items():
        i = idx[gt]
        for pred, n in c.items():
            if pred in idx:
                mat[i, idx[pred]] = float(n)
    return labels, mat


def select_top_labels(labels: list[str], mat: np.ndarray, top_n: int) -> tuple[list[str], np.ndarray]:
    if top_n <= 0 or top_n >= len(labels):
        return labels, mat
    support = mat.sum(axis=1)
    keep = np.argsort(-support)[:top_n]
    keep = np.sort(keep)
    out_labels = [labels[i] for i in keep]
    out_mat = mat[np.ix_(keep, keep)]
    return out_labels, out_mat


def row_normalize(mat: np.ndarray) -> np.ndarray:
    denom = mat.sum(axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return mat / denom


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confusion-csv", required=True, type=str)
    parser.add_argument("--output-png", required=True, type=str)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()

    csv_path = Path(args.confusion_csv)
    out_png = Path(args.output_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    labels, mat = load_confusion(csv_path)
    labels, mat = select_top_labels(labels, mat, args.top_n)
    if args.normalize:
        mat = row_normalize(mat)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_title("Gesture Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"saved confusion plot: {out_png}")


if __name__ == "__main__":
    main()
