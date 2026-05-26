#!/usr/bin/env python3
"""
One-shot SSVP SignT5 generation from a single .pt feature file.

Run inside WSL with the same conda env as feature extraction, e.g.:

  env PYTHONPATH=/mnt/d/capstone_data/third_party/ssvp_slt/translation:\\
/mnt/d/capstone_data/third_party/ssvp_slt/src \\
  /home/.../bin/python pipelines/run_ssvp_g2t_one.py \\
  --feature-pt /mnt/d/capstone_data/ssvp_features_dm70_demo_200/0/00000/0000001-2022.6.14.pt \\
  --checkpoint /path/to/best_model.pth

Prints one JSON line to stdout: {"ok": true, "text": "..."}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-pt", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--ssvp-root", type=str, default="/mnt/d/capstone_data/third_party/ssvp_slt")
    ap.add_argument("--t5", type=str, default="google/t5-v1_1-base")
    ap.add_argument("--feature-dim", type=int, default=768)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    root = Path(args.ssvp_root)
    sys.path.insert(0, str(root / "translation"))
    sys.path.insert(0, str(root / "src"))

    import torch
    from omegaconf import OmegaConf

    from utils_translation import create_model_and_tokenizer, postprocess_text
    import ssvp_slt.util.misc as misc

    cfg = OmegaConf.create(
        {
            "fairseq": False,
            "model": {
                "name_or_path": args.t5,
                "feature_dim": int(args.feature_dim),
                "from_scratch": False,
                "dropout": 0.3,
                "lower_case": False,
                "num_beams": 5,
            },
            "criterion": {"label_smoothing": 0.2},
            "data": {"max_target_positions": 128},
        }
    )

    model, tokenizer = create_model_and_tokenizer(cfg)
    misc.load_model(model, args.checkpoint)

    device = torch.device(args.device)
    model.to(device)
    model.eval()

    feats = torch.load(args.feature_pt, map_location=device)
    if not isinstance(feats, torch.Tensor):
        print(json.dumps({"ok": False, "text": "", "error": "feature file is not a tensor"}))
        return 2
    if feats.dim() != 2:
        print(json.dumps({"ok": False, "text": "", "error": f"expected 2D features, got shape {tuple(feats.shape)}"}))
        return 2

    src = feats.unsqueeze(0)
    attn = torch.ones(1, src.shape[1], device=device, dtype=torch.long)

    with torch.no_grad():
        generated = model.generate(
            inputs_embeds=src,
            attention_mask=attn,
            num_beams=int(cfg.model.num_beams),
            max_length=int(cfg.data.max_target_positions),
        )

    raw = tokenizer.batch_decode(generated, skip_special_tokens=True)
    text = postprocess_text(raw, do_truecase=False)[0]
    print(json.dumps({"ok": True, "text": text}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
