from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class GestureVideoMAENet(nn.Module):
    """
    HuggingFace VideoMAE wrapper for word-level sign classification.
    Expects frames in [B,T,C,H,W] with float values.
    """

    def __init__(self, num_classes: int, pretrained_name: str = "MCG-NJU/videomae-base") -> None:
        super().__init__()
        self._backend = "hf_videomae"
        self._image_mean = [0.5, 0.5, 0.5]
        self._image_std = [0.5, 0.5, 0.5]
        self._load_processor_stats(pretrained_name)
        if str(pretrained_name).lower().startswith("torchvision/"):
            self._backend = "torchvision_mvit"
            self.model = self._build_torchvision_mvit(pretrained_name, num_classes)
        else:
            self.model = self._build_hf_videomae(pretrained_name, num_classes)

    def _load_processor_stats(self, pretrained_name: str) -> None:
        if str(pretrained_name).lower().startswith("torchvision/"):
            return
        try:
            from transformers import AutoImageProcessor  # type: ignore
        except Exception:
            return
        try:
            processor = AutoImageProcessor.from_pretrained(pretrained_name)
            mean = getattr(processor, "image_mean", None)
            std = getattr(processor, "image_std", None)
            if isinstance(mean, (list, tuple)) and len(mean) == 3:
                self._image_mean = [float(x) for x in mean]
            if isinstance(std, (list, tuple)) and len(std) == 3:
                self._image_std = [float(x) for x in std]
        except Exception:
            # Keep safe defaults when processor config is unavailable.
            pass

    def _build_hf_videomae(self, pretrained_name: str, num_classes: int):
        try:
            from transformers import VideoMAEForVideoClassification  # type: ignore
        except Exception as exc:
            raise ImportError("transformers is required for VideoMAE.") from exc
        return VideoMAEForVideoClassification.from_pretrained(
            pretrained_name,
            num_labels=int(num_classes),
            ignore_mismatched_sizes=True,
        )

    def _build_torchvision_mvit(self, pretrained_name: str, num_classes: int):
        try:
            import torchvision.models.video as tvv
        except Exception as exc:
            raise ImportError("torchvision is required for torchvision/mvit_v2_s.") from exc
        variant = pretrained_name.split("/", 1)[1].strip().lower()
        if variant != "mvit_v2_s":
            raise ValueError(f"Unsupported torchvision video variant: {pretrained_name}")
        net = tvv.mvit_v2_s(weights=tvv.MViT_V2_S_Weights.KINETICS400_V1)
        in_f = int(net.head[-1].in_features)
        net.head[-1] = nn.Linear(in_f, int(num_classes))
        return net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize [0,1] RGB using pretrained processor stats.
        mean = torch.tensor(self._image_mean, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
        std = torch.tensor(self._image_std, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
        x = (x - mean) / torch.clamp(std, min=1e-6)
        if self._backend == "hf_videomae":
            # HF expects pixel_values [B,T,C,H,W]
            return self.model(pixel_values=x).logits
        # Torchvision video models expect [B,C,T,H,W]
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        return self.model(x)


class VideoMAEModel:
    def __init__(self, checkpoint_path: str | Path | None = None, device: torch.device | None = None) -> None:
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.net: GestureVideoMAENet | None = None
        self.idx_to_label: dict[int, str] = {}
        self.default_label = "unknown_gesture"
        if self.checkpoint_path and self.checkpoint_path.is_file():
            self._load(self.checkpoint_path)

    def _load(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location=self.device)
        if str(payload.get("model_type", "")) != "videomae_hf":
            return
        num_classes = int(payload["num_classes"])
        pretrained_name = str(payload.get("pretrained_name", "MCG-NJU/videomae-base"))
        net = GestureVideoMAENet(num_classes=num_classes, pretrained_name=pretrained_name)
        net.load_state_dict(payload["state_dict"], strict=False)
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
