from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class GesturePretrainedResnetLSTMNet(nn.Module):
    """
    Pretrained ResNet18 frame encoder + LSTM temporal head.
    This is a stronger fine-tuning baseline than a scratch CNN.
    """

    def __init__(self, num_classes: int, hidden_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        try:
            import torchvision.models as tvm
        except Exception as exc:
            raise ImportError("torchvision is required for pretrained_resnet_lstm.") from exc

        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.register_buffer(
            "_image_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_image_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.temporal = nn.LSTM(
            input_size=512,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,C,H,W]
        x = (x - self._image_mean.to(device=x.device, dtype=x.dtype)) / torch.clamp(
            self._image_std.to(device=x.device, dtype=x.dtype),
            min=1e-6,
        )
        b, t, c, h, w = x.shape
        feat = self.backbone(x.view(b * t, c, h, w))  # [B*T,512]
        feat = feat.view(b, t, -1)  # [B,T,512]
        z, _ = self.temporal(feat)
        return self.cls(z[:, -1, :])


class PretrainedResnetLSTMModel:
    def __init__(self, checkpoint_path: str | Path | None = None, device: torch.device | None = None) -> None:
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.net: GesturePretrainedResnetLSTMNet | None = None
        self.idx_to_label: dict[int, str] = {}
        self.default_label = "unknown_gesture"
        if self.checkpoint_path and self.checkpoint_path.is_file():
            self._load(self.checkpoint_path)

    def _load(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location=self.device)
        if str(payload.get("model_type", "")) != "pretrained_resnet_lstm":
            return
        num_classes = int(payload["num_classes"])
        hidden_dim = int(payload.get("hidden_dim", 256))
        net = GesturePretrainedResnetLSTMNet(num_classes=num_classes, hidden_dim=hidden_dim, pretrained=False)
        net.load_state_dict(payload["state_dict"])
        net.to(self.device)
        net.eval()
        self.net = net
        self.idx_to_label = {int(k): str(v) for k, v in (payload.get("idx_to_label", {}) or {}).items()}
        if self.idx_to_label:
            self.default_label = self.idx_to_label.get(0, self.default_label)

    def predict_top_k(self, inputs, k: int = 3):
        if self.net is None:
            return [self.default_label]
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
        return self.predict_top_k(inputs, k=1)[0]
