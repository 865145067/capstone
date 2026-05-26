from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset
from models.gesture.landmark_temporal import GestureLandmarkGRUNet, GestureLandmarkTransformerNet
from pipelines.run_wlasl_fusion_stacking import _result_to_holisticfocus_vector, _result_to_holisticfocusv2_vector
from utils.seed import set_seed


def _resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        _ = torch.zeros((1,), device="cuda")
        return torch.device("cuda")
    except Exception:
        return torch.device("cpu")


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _cache_path(cache_root: Path, feature_name: str, split: str, video_id: str, sequence_length: int, input_size: int) -> Path:
    return cache_root / feature_name / split / f"{video_id}_t{sequence_length}_s{input_size}.npy"


def _build_detector(asset_root: Path) -> tuple[ExitStack, Any]:
    import mediapipe as mp  # type: ignore

    asset_path = asset_root / "holistic_landmarker.task"
    if not asset_path.is_file():
        raise FileNotFoundError(f"Mediapipe holistic model not found: {asset_path}")

    stack = ExitStack()
    base_options = mp.tasks.BaseOptions(model_asset_path=str(asset_path))
    options = mp.tasks.vision.HolisticLandmarkerOptions(base_options=base_options)
    detector_ctx = mp.tasks.vision.HolisticLandmarker.create_from_options(options)
    detector = stack.enter_context(detector_ctx)
    return stack, detector


def _extract_sequence(frames: torch.Tensor, detector: Any, feature_name: str) -> np.ndarray:
    import mediapipe as mp  # type: ignore

    seq: list[np.ndarray] = []
    for fr in frames:
        rgb = fr.permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(image)
        if feature_name == "holisticfocus":
            seq.append(_result_to_holisticfocus_vector(result))
        elif feature_name == "holisticfocusv2":
            seq.append(_result_to_holisticfocusv2_vector(result))
        else:
            raise ValueError(f"Unsupported feature_name: {feature_name}")
    return np.stack(seq, axis=0).astype(np.float32)


def _precompute_split(
    ds: WLASLDataset,
    detector: Any,
    cache_root: Path,
    feature_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    t0 = time.time()
    for idx in range(len(ds)):
        item = ds[idx]
        cache_path = _cache_path(
            cache_root=cache_root,
            feature_name=feature_name,
            split=ds.split,
            video_id=str(item["video_id"]),
            sequence_length=int(ds.sequence_length),
            input_size=int(ds.input_size),
        )
        if cache_path.is_file():
            seq = np.load(cache_path)
        else:
            seq = _extract_sequence(item["frames"], detector=detector, feature_name=feature_name)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, seq.astype(np.float32))
        xs.append(seq.astype(np.float32))
        ys.append(int(item["target"]))
        if (idx + 1) % 25 == 0 or idx + 1 == len(ds):
            print(f"[precompute] split={ds.split} {idx+1}/{len(ds)} elapsed={time.time()-t0:.1f}s", flush=True)
    return np.stack(xs, axis=0).astype(np.float32), np.asarray(ys, dtype=np.int64)


def _make_loaders(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def _restrict_dataset_labels(ds: WLASLDataset, labels: list[str]) -> None:
    keep = [str(x).strip() for x in labels if str(x).strip()]
    if not keep:
        return
    keep_set = set(keep)
    samples = [row for row in ds.samples if str(row["label"]) in keep_set]
    new_label_to_idx = {label: idx for idx, label in enumerate(keep)}
    for row in samples:
        row["target"] = int(new_label_to_idx[str(row["label"])])
    ds.samples = samples
    ds.label_to_idx = new_label_to_idx
    ds.idx_to_label = {idx: label for label, idx in new_label_to_idx.items()}


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device, top_k: int = 5) -> tuple[float, float]:
    model.eval()
    total = 0
    top1 = 0
    topk = 0
    with torch.no_grad():
        for seq, target in loader:
            seq = seq.to(device)
            target = target.to(device)
            logits = model(seq)
            pred = torch.argmax(logits, dim=1)
            top1 += int((pred == target).sum().item())
            kk = min(max(1, int(top_k)), logits.shape[1])
            hit = (torch.topk(logits, k=kk, dim=1).indices == target.unsqueeze(1)).any(dim=1)
            topk += int(hit.sum().item())
            total += int(target.numel())
    if total == 0:
        return 0.0, 0.0
    return top1 / total, topk / total


def _build_model(cfg: dict[str, Any], input_dim: int, num_classes: int) -> nn.Module:
    model_name = str(cfg.get("model_name", "landmark_gru")).strip().lower()
    common = dict(
        input_dim=int(input_dim),
        num_classes=int(num_classes),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg.get("dropout", 0.2)),
    )
    if model_name == "landmark_transformer":
        return GestureLandmarkTransformerNet(
            **common,
            nhead=int(cfg.get("nhead", 4)),
        )
    return GestureLandmarkGRUNet(
        **common,
        bidirectional=bool(cfg.get("bidirectional", True)),
    )


def _checkpoint_payload(
    cfg: dict[str, Any],
    model: nn.Module,
    train_ds: WLASLDataset,
    input_dim: int,
) -> dict[str, Any]:
    payload = {
        "model_type": str(cfg.get("model_name", "landmark_gru")).strip().lower(),
        "input_dim": int(input_dim),
        "num_classes": len(train_ds.label_to_idx),
        "hidden_dim": int(cfg.get("hidden_dim", 256)),
        "num_layers": int(cfg.get("num_layers", 2)),
        "dropout": float(cfg.get("dropout", 0.2)),
        "idx_to_label": train_ds.idx_to_label,
        "state_dict": model.state_dict(),
    }
    if payload["model_type"] == "landmark_transformer":
        payload["nhead"] = int(cfg.get("nhead", 4))
    else:
        payload["bidirectional"] = bool(cfg.get("bidirectional", True))
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenHands-inspired WLASL landmark temporal training.")
    ap.add_argument(
        "--config",
        default=str(_ROOT / "configs" / "gesture_landmark_temporal.yaml"),
        help="Path to YAML config.",
    )
    args = ap.parse_args()

    cfg = _load_yaml(Path(args.config))
    set_seed(int(cfg.get("seed", 42)))
    device = _resolve_device()
    print(f"[device] {device}", flush=True)

    json_path = str(cfg.get("json_path", "")).strip()
    if json_path:
        os.environ["WLASL_JSON"] = json_path

    data_root = str(cfg.get("data_root", "D:/capstone_data/wlasl"))
    feature_name = str(cfg.get("feature_name", "holisticfocusv2")).strip().lower()
    run_name = str(cfg.get("run_name", "wlasl30_landmark_temporal")).strip() or "wlasl30_landmark_temporal"
    report_dir = _ROOT / "artifacts" / "reports" / "gesture"
    ckpt_dir = _ROOT / "artifacts" / "checkpoints" / "gesture"
    cache_root = _ROOT / "artifacts" / "cache" / "gesture" / "wlasl_landmark_sequences"
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    common = dict(
        data_root=data_root,
        top_k=int(cfg.get("top_k_classes", 30)),
        return_frames=True,
        sequence_length=int(cfg.get("sequence_length", 16)),
        input_size=int(cfg.get("input_size", 160)),
    )
    train_ds = WLASLDataset(
        split="train",
        max_samples=cfg.get("max_train_samples", None),
        augment=bool(cfg.get("augment", False)),
        **common,
    )
    val_ds = WLASLDataset(
        split="val",
        max_samples=cfg.get("max_val_samples", None),
        augment=False,
        **common,
    )
    test_ds = WLASLDataset(
        split="test",
        max_samples=cfg.get("max_test_samples", None),
        augment=False,
        **common,
    )
    class_filter_labels = [str(x).strip() for x in (cfg.get("class_filter_labels") or []) if str(x).strip()]
    if class_filter_labels:
        _restrict_dataset_labels(train_ds, class_filter_labels)
        _restrict_dataset_labels(val_ds, class_filter_labels)
        _restrict_dataset_labels(test_ds, class_filter_labels)
    print(
        f"[data] classes={len(train_ds.label_to_idx)} train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
        f"feature={feature_name} seq={common['sequence_length']} size={common['input_size']}",
        flush=True,
    )

    mediapipe_root = _ROOT / "artifacts" / "models" / "mediapipe"
    with ExitStack() as outer_stack:
        detector_stack, detector = _build_detector(mediapipe_root)
        outer_stack.enter_context(detector_stack)
        x_train, y_train = _precompute_split(train_ds, detector=detector, cache_root=cache_root, feature_name=feature_name)
        x_val, y_val = _precompute_split(val_ds, detector=detector, cache_root=cache_root, feature_name=feature_name)
        x_test, y_test = _precompute_split(test_ds, detector=detector, cache_root=cache_root, feature_name=feature_name)

    input_dim = int(x_train.shape[-1])
    train_loader, val_loader = _make_loaders(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        batch_size=int(cfg.get("batch_size", 16)),
        num_workers=int(cfg.get("num_workers", 0)),
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test)),
        batch_size=int(cfg.get("batch_size", 16)),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 0)),
    )

    model = _build_model(cfg, input_dim=input_dim, num_classes=len(train_ds.label_to_idx)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    if bool(cfg.get("class_weighted_loss", True)):
        counts = np.bincount(y_train, minlength=len(train_ds.label_to_idx)).astype(np.float32)
        counts[counts == 0.0] = 1.0
        weights = counts.sum() / counts
        weights = weights / weights.mean()
        loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))
    else:
        loss_fn = nn.CrossEntropyLoss()

    best_metric = -1.0
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    csv_path = report_dir / f"{run_name}_train_log.csv"
    json_path = report_dir / f"{run_name}_report.json"

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_top1", "val_top5"])

    epochs = int(cfg.get("epochs", 12))
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_seen = 0
        t0 = time.time()
        for seq, target in train_loader:
            seq = seq.to(device)
            target = target.to(device)
            logits = model(seq)
            loss = loss_fn(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.get("grad_clip", 1.0)))
            opt.step()
            bs = int(target.numel())
            total_loss += float(loss.item()) * bs
            total_seen += bs

        train_loss = total_loss / max(1, total_seen)
        val_top1, val_top5 = _evaluate(model, val_loader, device=device, top_k=5)
        print(
            f"[epoch {epoch+1}/{epochs}] loss={train_loss:.4f} val_top1={val_top1:.4f} val_top5={val_top5:.4f} "
            f"elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, f"{train_loss:.6f}", f"{val_top1:.6f}", f"{val_top5:.6f}"])

        if val_top1 >= best_metric:
            best_metric = val_top1
            torch.save(_checkpoint_payload(cfg, model, train_ds, input_dim=input_dim), ckpt_path)

    payload = torch.load(ckpt_path, map_location=device)
    model = _build_model(cfg, input_dim=input_dim, num_classes=len(train_ds.label_to_idx)).to(device)
    model.load_state_dict(payload["state_dict"])
    val_top1, val_top5 = _evaluate(model, val_loader, device=device, top_k=5)
    test_top1, test_top5 = _evaluate(model, test_loader, device=device, top_k=5)

    report = {
        "run_name": run_name,
        "json_path": os.environ.get("WLASL_JSON", ""),
        "feature_name": feature_name,
        "model_name": str(cfg.get("model_name", "landmark_gru")),
        "class_filter_labels": class_filter_labels,
        "input_dim": input_dim,
        "classes": len(train_ds.label_to_idx),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "val_top1": round(float(val_top1), 4),
        "val_top5": round(float(val_top5), 4),
        "test_top1": round(float(test_top1), 4),
        "test_top5": round(float(test_top5), 4),
        "checkpoint_path": str(ckpt_path),
        "train_log_csv": str(csv_path),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
