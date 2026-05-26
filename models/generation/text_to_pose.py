from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class TextToPoseNet(nn.Module):
    """
    Baseline text-to-pose generator:
    pretrained text encoder (HF) + lightweight MLP decoder.
    """

    def __init__(
        self,
        text_hidden_dim: int,
        pose_steps: int = 120,
        pose_dim: int = 75,
        decoder_hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.pose_steps = int(pose_steps)
        self.pose_dim = int(pose_dim)
        self.decoder = nn.Sequential(
            nn.Linear(int(text_hidden_dim), int(decoder_hidden_dim)),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(int(decoder_hidden_dim), self.pose_steps * self.pose_dim),
        )

    def forward(self, text_features: torch.Tensor) -> torch.Tensor:
        out = self.decoder(text_features)  # [B, steps*dim]
        return out.view(text_features.shape[0], self.pose_steps, self.pose_dim)


@dataclass
class _HFTextEncoder:
    model_name: str
    device: torch.device
    freeze: bool = True

    def __post_init__(self) -> None:
        try:
            from transformers import AutoModel, AutoTokenizer  # type: ignore
        except Exception as exc:
            raise ImportError(
                "transformers is required for text_to_pose baseline. "
                "Install with: python -m pip install transformers sentencepiece"
            ) from exc
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._enc = AutoModel.from_pretrained(self.model_name).to(self.device)
        if self.freeze:
            self._enc.eval()
            for p in self._enc.parameters():
                p.requires_grad = False

    @property
    def hidden_size(self) -> int:
        return int(getattr(self._enc.config, "hidden_size"))

    def encode(self, texts: list[str]) -> torch.Tensor:
        batch = self._tok(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        if self.freeze:
            with torch.no_grad():
                out = self._enc(**batch).last_hidden_state
        else:
            out = self._enc(**batch).last_hidden_state
        # Mean-pool across token dimension
        return out.mean(dim=1)


class TextToPoseModel:
    def __init__(self, checkpoint_path: str | Path | None = None, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.text_encoder: _HFTextEncoder | None = None
        self.net: TextToPoseNet | None = None
        self.pose_steps = 120
        self.pose_dim = 75
        if self.checkpoint_path and self.checkpoint_path.is_file():
            self._load(self.checkpoint_path)

    def _load(self, ckpt_path: Path) -> None:
        payload: dict[str, Any] = torch.load(ckpt_path, map_location=self.device)
        model_name = str(payload.get("hf_model_name", "distilbert-base-uncased"))
        freeze = bool(payload.get("freeze_text_encoder", True))
        self.text_encoder = _HFTextEncoder(model_name=model_name, device=self.device, freeze=freeze)
        self.pose_steps = int(payload.get("pose_steps", 120))
        self.pose_dim = int(payload.get("pose_dim", 75))
        self.net = TextToPoseNet(
            text_hidden_dim=self.text_encoder.hidden_size,
            pose_steps=self.pose_steps,
            pose_dim=self.pose_dim,
            decoder_hidden_dim=int(payload.get("decoder_hidden_dim", 512)),
        ).to(self.device)
        self.net.load_state_dict(payload["state_dict"])
        self.net.eval()

    def generate(self, text: str) -> dict[str, Any]:
        if self.text_encoder is None or self.net is None:
            return {"poses": [], "text": text}
        with torch.no_grad():
            features = self.text_encoder.encode([text])
            pred = self.net(features)[0].detach().cpu().tolist()
        return {"poses": pred, "text": text}
