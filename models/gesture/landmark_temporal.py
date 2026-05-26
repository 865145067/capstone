from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class TemporalAttentionPool(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        attn = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return torch.sum(x * attn.unsqueeze(-1), dim=1)


class GestureLandmarkGRUNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.pool = TemporalAttentionPool(out_dim)
        self.cls = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        z = self.input_proj(x)
        z, _ = self.gru(z)
        pooled = self.pool(z)
        return self.cls(pooled)


class GestureLandmarkTransformerNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
            dropout=dropout,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pool = TemporalAttentionPool(hidden_dim)
        self.cls = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        z = self.input_proj(x)
        z = self.encoder(z)
        pooled = self.pool(z)
        return self.cls(pooled)


class LandmarkTemporalModel:
    def __init__(self, checkpoint_path: str | Path | None = None, device: str | None = None) -> None:
        raw = (device or "auto").lower()
        if raw == "auto":
            raw = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(raw)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.net: GestureLandmarkGRUNet | GestureLandmarkTransformerNet | None = None
        self.idx_to_label: dict[int, str] = {}
        self.default_label = "unknown_gesture"
        if self.checkpoint_path and self.checkpoint_path.is_file():
            self._load(self.checkpoint_path)

    def _load(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location=self.device)
        model_type = str(payload.get("model_type", "landmark_gru"))
        kwargs = dict(
            input_dim=int(payload["input_dim"]),
            num_classes=int(payload["num_classes"]),
            hidden_dim=int(payload.get("hidden_dim", 256)),
            num_layers=int(payload.get("num_layers", 2)),
            dropout=float(payload.get("dropout", 0.2)),
        )
        if model_type == "landmark_transformer":
            kwargs["nhead"] = int(payload.get("nhead", 4))
            net = GestureLandmarkTransformerNet(**kwargs)
        else:
            kwargs["bidirectional"] = bool(payload.get("bidirectional", True))
            net = GestureLandmarkGRUNet(**kwargs)
        net.load_state_dict(payload["state_dict"])
        net.to(self.device)
        net.eval()
        self.net = net
        self.idx_to_label = {int(k): str(v) for k, v in (payload.get("idx_to_label", {}) or {}).items()}
        if self.idx_to_label:
            self.default_label = self.idx_to_label.get(0, self.default_label)

    def predict_top_k(self, seq: torch.Tensor, k: int = 3) -> list[str]:
        if self.net is None:
            return [self.default_label]
        if seq.ndim == 2:
            seq = seq.unsqueeze(0)
        seq = seq.to(self.device)
        with torch.no_grad():
            logits = self.net(seq)
            topk = min(max(1, int(k)), logits.shape[1])
            idx = torch.topk(logits, k=topk, dim=1).indices.squeeze(0).tolist()
        return [self.idx_to_label.get(int(i), self.default_label) for i in idx]

    def predict(self, seq: torch.Tensor) -> str:
        top = self.predict_top_k(seq, k=1)
        return top[0] if top else self.default_label
