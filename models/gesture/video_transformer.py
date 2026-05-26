from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from models.gesture.cnn_lstm import CNNLSTMModel


class GestureVideoTransformerNet(nn.Module):
    """
    Lightweight temporal transformer for gesture classification.
    Input: [B,T,C,H,W]
    """

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.frame_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
            dropout=0.1,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        feat = self.frame_cnn(x).flatten(1)  # [B*T,H]
        feat = feat.reshape(b, t, -1)  # [B,T,H]
        z = self.encoder(feat)  # [B,T,H]
        pooled = z.mean(dim=1)  # mean pooling over time
        return self.cls(pooled)


class VideoTransformerModel:
    def __init__(self, checkpoint_path: str | Path | None = None, device: str | None = None) -> None:
        # Keep a safe fallback model that does not try to parse transformer checkpoints.
        self._fallback = CNNLSTMModel(None, device=device)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = self._fallback.device
        self.net: GestureVideoTransformerNet | None = None
        self.idx_to_label: dict[int, str] = {}
        self.default_label = self._fallback.default_label
        if self.checkpoint_path:
            self._try_load_transformer(self.checkpoint_path)

    def _try_load_transformer(self, path: Path) -> None:
        if not path.is_file() or path.suffix.lower() not in (".pt", ".pth"):
            return
        payload: dict[str, Any] = torch.load(path, map_location=self.device)
        if str(payload.get("model_type", "")) != "video_transformer":
            return
        num_classes = int(payload["num_classes"])
        hidden_dim = int(payload.get("hidden_dim", 256))
        nhead = int(payload.get("nhead", 4))
        num_layers = int(payload.get("num_layers", 2))
        net = GestureVideoTransformerNet(
            num_classes=num_classes, hidden_dim=hidden_dim, nhead=nhead, num_layers=num_layers
        )
        net.load_state_dict(payload["state_dict"])
        net.to(self.device)
        net.eval()
        self.net = net
        self.idx_to_label = {int(k): str(v) for k, v in (payload.get("idx_to_label", {}) or {}).items()}
        if self.idx_to_label:
            self.default_label = self.idx_to_label.get(0, self.default_label)

    def predict_top_k(self, inputs, k: int = 3):
        if self.net is None:
            return self._fallback.predict_top_k(inputs, k=k)
        frames = inputs.get("frames") if isinstance(inputs, dict) else None
        if not isinstance(frames, torch.Tensor):
            return [self.default_label]
        x = frames.unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.net(x)
            topk = min(max(1, int(k)), logits.shape[1])
            idx = torch.topk(logits, k=topk, dim=1).indices.squeeze(0).tolist()
        return [self.idx_to_label.get(int(i), self.default_label) for i in idx]

    def predict(self, inputs):
        top = self.predict_top_k(inputs, k=1)
        return top[0] if top else self.default_label
