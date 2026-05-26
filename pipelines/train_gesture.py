from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.aslcitizen_dataset import ASLCitizenDataset
from datasets.wlasl_dataset import WLASLDataset
from models.gesture.cnn_lstm import GestureCNNLSTMNet
from models.gesture.pretrained_resnet_lstm import GesturePretrainedResnetLSTMNet
from models.gesture.videomae_hf import GestureVideoMAENet
from models.gesture.video_transformer import GestureVideoTransformerNet
from utils.seed import set_seed


def _resolve_runtime_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        _ = torch.zeros((1,), device="cuda")
        return torch.device("cuda")
    except Exception:
        return torch.device("cpu")


def _collate(batch):
    frames = torch.stack([x["frames"] for x in batch], dim=0)  # [B,T,C,H,W]
    targets = torch.stack([x["target"] for x in batch], dim=0)  # [B]
    return frames, targets


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device, top_k: int = 5) -> tuple[float, float]:
    model.eval()
    top1_correct = 0
    topk_correct = 0
    total = 0
    with torch.no_grad():
        for frames, targets in loader:
            frames = frames.to(device)
            targets = targets.to(device)
            logits = model(frames)
            pred = torch.argmax(logits, dim=1)  # top-1
            top1_correct += int((pred == targets).sum().item())
            k = min(max(1, int(top_k)), logits.shape[1])
            topk_idx = torch.topk(logits, k=k, dim=1).indices
            # target is in any of top-k predictions
            hit = (topk_idx == targets.unsqueeze(1)).any(dim=1)
            topk_correct += int(hit.sum().item())
            total += int(targets.numel())
    if total == 0:
        return 0.0, 0.0
    return top1_correct / total, topk_correct / total


def _load_gesture_cfg() -> dict:
    cfg = _ROOT / "configs" / "gesture_config.yaml"
    if not cfg.is_file():
        return {}
    with open(cfg, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--model-name",
        type=str,
        default="cnn_lstm",
        choices=["cnn_lstm", "video_transformer", "pretrained_resnet_lstm", "videomae_hf"],
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--top-k-classes", type=int, default=100)
    parser.add_argument("--max-train-samples", type=int, default=256)
    parser.add_argument("--max-val-samples", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--input-size", type=int, default=160)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-top-k", type=int, default=5)
    parser.add_argument("--save-best-by", choices=["top1", "topk"], default="top1")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--pretrained-name", type=str, default="MCG-NJU/videomae-base")
    parser.add_argument("--dataset-name", choices=["aslcitizen", "wlasl"], default="")
    parser.add_argument(
        "--data-root",
        type=str,
        default="",
        help="Override configs/gesture_config.yaml data_root (required if that points to another dataset).",
    )
    parser.add_argument(
        "--log-every-steps",
        type=int,
        default=100,
        help="Print plain-text heartbeat every N training steps (0 disables).",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = _resolve_runtime_device()
    print(f"device={device}")

    gcfg = _load_gesture_cfg()
    dataset_name = str(args.dataset_name or gcfg.get("dataset_name", "aslcitizen")).strip().lower()
    data_root = (args.data_root or "").strip() or gcfg.get("data_root", None)
    if dataset_name == "wlasl" and data_root and "wlasl" not in str(data_root).lower():
        data_root = r"D:/capstone_data/wlasl"
        print(f"[train_gesture] dataset=wlasl: overriding data_root -> {data_root}")
    if dataset_name == "wlasl":
        train_ds = WLASLDataset(
            data_root=data_root,
            split="train",
            top_k=args.top_k_classes,
            return_frames=True,
            sequence_length=args.sequence_length,
            input_size=args.input_size,
            max_samples=args.max_train_samples,
            augment=args.augment,
        )
        val_ds = WLASLDataset(
            data_root=data_root,
            split="val",
            top_k=args.top_k_classes,
            return_frames=True,
            sequence_length=args.sequence_length,
            input_size=args.input_size,
            max_samples=args.max_val_samples,
            augment=False,
        )
    elif dataset_name == "aslcitizen":
        train_ds = ASLCitizenDataset(
            data_root=data_root,
            split="train",
            return_frames=True,
            sequence_length=args.sequence_length,
            input_size=args.input_size,
            max_samples=args.max_train_samples,
        )
        val_ds = ASLCitizenDataset(
            data_root=data_root,
            split="val",
            return_frames=True,
            sequence_length=args.sequence_length,
            input_size=args.input_size,
            max_samples=args.max_val_samples,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    if len(train_ds) == 0:
        raise RuntimeError(f"No train samples found for dataset={dataset_name}.")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate,
    )

    if args.model_name == "video_transformer":
        model = GestureVideoTransformerNet(
            num_classes=len(train_ds.label_to_idx),
            hidden_dim=args.hidden_dim,
            nhead=args.nhead,
            num_layers=args.num_layers,
        ).to(device)
    elif args.model_name == "videomae_hf":
        model = GestureVideoMAENet(
            num_classes=len(train_ds.label_to_idx),
            pretrained_name=args.pretrained_name,
        ).to(device)
        if args.freeze_backbone:
            if hasattr(model.model, "videomae"):
                for p in model.model.videomae.parameters():
                    p.requires_grad = False
            else:
                for p in model.model.parameters():
                    p.requires_grad = False
                # keep classifier head trainable
                if hasattr(model.model, "head") and hasattr(model.model.head, "__getitem__"):
                    for p in model.model.head[-1].parameters():
                        p.requires_grad = True
    elif args.model_name == "pretrained_resnet_lstm":
        model = GesturePretrainedResnetLSTMNet(
            num_classes=len(train_ds.label_to_idx),
            hidden_dim=args.hidden_dim,
            pretrained=True,
        ).to(device)
        if args.freeze_backbone:
            for p in model.backbone.parameters():
                p.requires_grad = False
    else:
        model = GestureCNNLSTMNet(num_classes=len(train_ds.label_to_idx), hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.class_weighted_loss:
        counts = torch.zeros(len(train_ds.label_to_idx), dtype=torch.float32)
        for s in train_ds.samples:
            counts[int(s["target"])] += 1.0
        counts[counts == 0] = 1.0
        weights = counts.sum() / counts
        weights = weights / weights.mean()
        loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    else:
        loss_fn = nn.CrossEntropyLoss()

    out_dir = _ROOT / "artifacts" / "checkpoints" / "gesture"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = _ROOT / "artifacts" / "reports" / "gesture"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = args.run_name.strip() or (
        f"{dataset_name}_t{args.sequence_length}_s{args.input_size}"
        f"_bs{args.batch_size}_e{args.epochs}"
    )
    out_path = out_dir / f"gesture_{args.model_name}_{tag}.pt"
    train_csv = log_dir / f"{tag}_train_log.csv"

    print(
        "train_config: "
        f"model={args.model_name}, "
        f"dataset={dataset_name}, "
        f"seed={args.seed}, "
        f"augment={args.augment}, "
        f"class_weighted_loss={args.class_weighted_loss}, "
        f"top_k_classes={args.top_k_classes}, "
        f"train_samples={len(train_ds)}, val_samples={len(val_ds)}, "
        f"seq={args.sequence_length}, size={args.input_size}, bs={args.batch_size}, epochs={args.epochs}"
    )

    best_score = -1.0
    with open(train_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_top1", "val_topk", "save_metric"])

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        steps = 0
        pbar = tqdm(
            train_loader,
            desc=f"epoch {epoch+1}/{args.epochs}",
            leave=True,
            disable=args.no_progress,
        )
        for frames, targets in pbar:
            frames = frames.to(device)
            targets = targets.to(device)
            opt.zero_grad()
            logits = model(frames)
            loss = loss_fn(logits, targets)
            loss.backward()
            opt.step()
            running += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{(running/max(1,steps)):.4f}")
            if int(args.log_every_steps) > 0 and steps % int(args.log_every_steps) == 0:
                print(
                    f"[heartbeat] epoch={epoch+1}/{args.epochs} step={steps}/{len(train_loader)} "
                    f"loss={loss.item():.4f} avg_loss={(running/max(1,steps)):.4f}",
                    flush=True,
                )
        train_loss = running / max(1, steps)
        val_top1, val_topk = _evaluate(model, val_loader, device, top_k=args.val_top_k)
        save_metric = val_top1 if args.save_best_by == "top1" else val_topk
        print(
            f"epoch={epoch+1} train_loss={train_loss:.4f} "
            f"val_top1={val_top1:.4f} val_top{args.val_top_k}={val_topk:.4f}"
        )

        with open(train_csv, "a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, f"{train_loss:.6f}", f"{val_top1:.6f}", f"{val_topk:.6f}", f"{save_metric:.6f}"])

        if save_metric >= best_score:
            best_score = save_metric
            payload = {
                "model_type": args.model_name,
                "num_classes": len(train_ds.label_to_idx),
                "hidden_dim": args.hidden_dim,
                "nhead": args.nhead,
                "num_layers": args.num_layers,
                "idx_to_label": train_ds.idx_to_label,
                "state_dict": model.state_dict(),
                "sequence_length": args.sequence_length,
                "input_size": args.input_size,
                "seed": args.seed,
                "best_by": args.save_best_by,
                "best_score": float(best_score),
                "freeze_backbone": bool(args.freeze_backbone),
                "pretrained_name": args.pretrained_name,
            }
            torch.save(payload, out_path)
            print(f"saved checkpoint: {out_path}")

    print(f"best_{args.save_best_by}={best_score:.4f}")
    print(f"train_log_csv={train_csv}")


if __name__ == "__main__":
    main()
