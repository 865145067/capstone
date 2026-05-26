from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.generation.text_to_pose import TextToPoseNet, _HFTextEncoder
from utils.seed import set_seed


def _read_jsonl(path: Path, max_samples: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def _pad_pose(seq: list[list[float]], pose_steps: int, pose_dim: int) -> torch.Tensor:
    out = torch.zeros((pose_steps, pose_dim), dtype=torch.float32)
    n = min(len(seq), pose_steps)
    for i in range(n):
        row = seq[i]
        m = min(len(row), pose_dim)
        if m > 0:
            out[i, :m] = torch.tensor(row[:m], dtype=torch.float32)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=str, required=True)
    parser.add_argument("--val-jsonl", type=str, default="")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hf-model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--freeze-text-encoder", action="store_true")
    parser.add_argument("--pose-steps", type=int, default=120)
    parser.add_argument("--pose-dim", type=int, default=75)
    parser.add_argument("--decoder-hidden-dim", type=int, default=512)
    parser.add_argument("--max-train-samples", type=int, default=20000)
    parser.add_argument("--max-val-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="how2sign_text2pose")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    train_rows = _read_jsonl(Path(args.train_jsonl), max_samples=args.max_train_samples)
    val_rows = _read_jsonl(Path(args.val_jsonl), max_samples=args.max_val_samples) if args.val_jsonl else []
    if not train_rows:
        raise RuntimeError("No generation training samples found.")

    text_encoder = _HFTextEncoder(
        model_name=args.hf_model_name,
        device=device,
        freeze=args.freeze_text_encoder,
    )
    net = TextToPoseNet(
        text_hidden_dim=text_encoder.hidden_size,
        pose_steps=args.pose_steps,
        pose_dim=args.pose_dim,
        decoder_hidden_dim=args.decoder_hidden_dim,
    ).to(device)

    params = list(net.parameters()) + ([] if args.freeze_text_encoder else list(text_encoder._enc.parameters()))
    opt = torch.optim.AdamW(params, lr=args.lr)
    loss_fn = nn.MSELoss()

    out_dir = _ROOT / "artifacts" / "checkpoints" / "generation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"generation_{args.run_name}.pt"

    def iter_batches(rows: list[dict], bs: int):
        for i in range(0, len(rows), bs):
            yield rows[i : i + bs]

    best_val = float("inf")
    for epoch in range(args.epochs):
        net.train()
        running = 0.0
        steps = 0
        pbar = tqdm(iter_batches(train_rows, args.batch_size), total=(len(train_rows) + args.batch_size - 1) // args.batch_size)
        pbar.set_description(f"gen epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            texts = [str(x.get("text", "")) for x in batch]
            target = torch.stack(
                [_pad_pose(x.get("poses", []), pose_steps=args.pose_steps, pose_dim=args.pose_dim) for x in batch],
                dim=0,
            ).to(device)
            feats = text_encoder.encode(texts)
            pred = net(feats)
            loss = loss_fn(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{running/max(1,steps):.4f}")

        train_loss = running / max(1, steps)
        val_loss = train_loss
        if val_rows:
            net.eval()
            v_running = 0.0
            v_steps = 0
            with torch.no_grad():
                for batch in iter_batches(val_rows, args.batch_size):
                    texts = [str(x.get("text", "")) for x in batch]
                    target = torch.stack(
                        [_pad_pose(x.get("poses", []), pose_steps=args.pose_steps, pose_dim=args.pose_dim) for x in batch],
                        dim=0,
                    ).to(device)
                    feats = text_encoder.encode(texts)
                    pred = net(feats)
                    v_running += float(loss_fn(pred, target).item())
                    v_steps += 1
            val_loss = v_running / max(1, v_steps)

        print(f"epoch={epoch+1} train_mse={train_loss:.6f} val_mse={val_loss:.6f}")
        if val_loss <= best_val:
            best_val = val_loss
            payload = {
                "model_type": "text_to_pose_hf",
                "hf_model_name": args.hf_model_name,
                "freeze_text_encoder": args.freeze_text_encoder,
                "pose_steps": args.pose_steps,
                "pose_dim": args.pose_dim,
                "decoder_hidden_dim": args.decoder_hidden_dim,
                "state_dict": net.state_dict(),
                "best_val_mse": float(best_val),
            }
            torch.save(payload, out_path)
            print(f"saved checkpoint: {out_path}")

    print(f"best_val_mse={best_val:.6f}")


if __name__ == "__main__":
    main()
