from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

class GestureCNNLSTMNet(nn.Module):
    def __init__(self, num_classes: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.feature = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,C,H,W]
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        feat = self.feature(x).flatten(1)  # [B*T, 128]
        feat = feat.reshape(b, t, 128)  # [B,T,128]
        out, _ = self.lstm(feat)  # [B,T,H]
        logits = self.classifier(out[:, -1, :])  # last timestep
        return logits


class CNNLSTMModel:
    """
    Runtime wrapper:
    - supports legacy JSON baseline checkpoints
    - supports real .pt/.pth checkpoints from GestureCNNLSTMNet
    """

    def __init__(self, checkpoint_path: str | Path | None = None, device: str | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.default_label = "unknown_gesture"
        self.class_priors: dict[str, int] = {}
        self.idx_to_label: dict[int, str] = {}
        self.device = self._resolve_device(device)
        self.net: GestureCNNLSTMNet | None = None

        if self.checkpoint_path:
            self._load_checkpoint(self.checkpoint_path)

    def _resolve_device(self, device: str | None) -> torch.device:
        raw = (device or "auto").lower()
        if raw == "auto":
            raw = "cuda" if torch.cuda.is_available() else "cpu"
        if raw == "cuda":
            if not torch.cuda.is_available():
                raw = "cpu"
            else:
                # Some brand-new GPUs may be visible but unsupported by current wheel.
                try:
                    _ = torch.zeros((1,), device="cuda")
                except Exception:
                    raw = "cpu"
        return torch.device(raw)

    def _load_json_baseline(self, path: Path) -> None:
        with open(path, encoding="utf-8") as f:
            data: dict[str, Any] = json.load(f)
        self.default_label = str(data.get("default_label") or self.default_label)
        priors = data.get("class_priors") or {}
        if isinstance(priors, dict):
            self.class_priors = {str(k): int(v) for k, v in priors.items()}

    def _load_torch_checkpoint(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location=self.device)
        num_classes = int(payload["num_classes"])
        hidden_dim = int(payload.get("hidden_dim", 256))
        idx_to_label_raw = payload.get("idx_to_label", {})
        self.idx_to_label = {int(k): str(v) for k, v in idx_to_label_raw.items()}
        if self.idx_to_label:
            self.default_label = self.idx_to_label.get(0, self.default_label)

        net = GestureCNNLSTMNet(num_classes=num_classes, hidden_dim=hidden_dim)
        net.load_state_dict(payload["state_dict"])
        net.to(self.device)
        net.eval()
        self.net = net

    def _load_checkpoint(self, path: Path) -> None:
        if not path.is_file():
            return
        if path.suffix.lower() in (".pt", ".pth"):
            self._load_torch_checkpoint(path)
        else:
            self._load_json_baseline(path)

    def predict(self, inputs: Any) -> str:
        top = self.predict_top_k(inputs, k=1)
        return top[0] if top else self.default_label

    def predict_top_k(self, inputs: Any, k: int = 3) -> list[str]:
        if self.net is None:
            return [self.default_label]

        frames = inputs.get("frames") if isinstance(inputs, dict) else None
        if frames is None:
            return [self.default_label]
        if not isinstance(frames, torch.Tensor):
            return [self.default_label]

        x = frames.unsqueeze(0).to(self.device)  # [1,T,C,H,W]
        with torch.no_grad():
            logits = self.net(x)
            topk = min(max(1, int(k)), logits.shape[1])
            idx = torch.topk(logits, k=topk, dim=1).indices.squeeze(0).tolist()
        labels: list[str] = []
        for i in idx:
            labels.append(self.idx_to_label.get(int(i), self.default_label))
        return labels
