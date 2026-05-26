from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from models.gesture.cnn_lstm import CNNLSTMModel
from models.gesture.pretrained_resnet_lstm import PretrainedResnetLSTMModel
from models.gesture.videomae_hf import VideoMAEModel
from models.gesture.video_transformer import VideoTransformerModel
from preprocess.video_preprocess import preprocess_video
from services.ssvp_g2t_service import SsvpG2tService
from services.wlasl_rule_rerank_service import WlaslRuleRerankService

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_GESTURE_CFG = _PROJECT_ROOT / "configs" / "gesture_config.yaml"
_RUNTIME_CFG = _PROJECT_ROOT / "configs" / "runtime_config.yaml"


class GestureService:
    _videoid_to_label: dict[str, str] | None = None

    def __init__(
        self,
        checkpoint_path: str | None = None,
        model_name: str | None = None,
        inference_mode: str | None = None,
        *,
        skip_g2t_backend: bool = False,
    ) -> None:
        self._cfg = self._load_yaml(_GESTURE_CFG)
        self._last_meta = ""
        self._g2t_backend = str(self._cfg.get("g2t_backend", "legacy")).strip().lower()
        self._skip_g2t_backend = bool(skip_g2t_backend)
        self._ssvp_g2t: SsvpG2tService | None = None
        self._wlasl_rule_rerank: WlaslRuleRerankService | None = None
        ckpt = checkpoint_path or self._cfg.get("checkpoint_path")
        self._model_name = str(model_name or self._cfg.get("model_name", "cnn_lstm")).strip().lower()
        self._inference_mode = str(inference_mode or self._cfg.get("inference_mode", "auto")).strip().lower()
        if self._model_name == "video_transformer":
            self._model = VideoTransformerModel(ckpt if ckpt else None)
        elif self._model_name == "videomae_hf":
            self._model = VideoMAEModel(ckpt if ckpt else None)
        elif self._model_name == "pretrained_resnet_lstm":
            self._model = PretrainedResnetLSTMModel(ckpt if ckpt else None)
        else:
            self._model = CNNLSTMModel(ckpt if ckpt else None)
        if self._g2t_backend == "legacy":
            self._ensure_videoid_map()

    def last_meta_line(self) -> str:
        return self._last_meta

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _resolve_wlasl_json(self) -> Path | None:
        gcfg = self._load_yaml(_GESTURE_CFG)
        wlasl_root = gcfg.get("wlasl_data_root")
        wlasl_json = str(gcfg.get("wlasl_json", "wlasl_repo/start_kit/WLASL_v0.3.json")).strip()
        if wlasl_root:
            p = Path(str(wlasl_root)) / wlasl_json
            if p.is_file():
                return p
        data_root = gcfg.get("data_root")
        if data_root:
            p = Path(str(data_root)) / "wlasl_repo" / "start_kit" / "WLASL_v0.3.json"
            if p.is_file():
                return p

        rcfg = self._load_yaml(_RUNTIME_CFG)
        runtime_root = rcfg.get("data_root")
        if runtime_root:
            p = Path(str(runtime_root)) / "wlasl" / "wlasl_repo" / "start_kit" / "WLASL_v0.3.json"
            if p.is_file():
                return p
        return None

    def _ensure_videoid_map(self) -> None:
        if GestureService._videoid_to_label is not None:
            return
        out: dict[str, str] = {}
        json_path = self._resolve_wlasl_json()
        if json_path is None:
            GestureService._videoid_to_label = out
            return
        with open(json_path, encoding="utf-8") as f:
            rows = json.load(f)
        for row in rows:
            gloss = str(row.get("gloss", "")).strip()
            if not gloss:
                continue
            for inst in row.get("instances", []):
                vid = str(inst.get("video_id", "")).strip()
                if vid:
                    out[vid] = gloss
        GestureService._videoid_to_label = out

    def _effective_backend(self, backend_override: str | None) -> str:
        override = str(backend_override or "").strip().lower()
        return override or self._g2t_backend

    def _get_ssvp_service(self) -> SsvpG2tService:
        if self._ssvp_g2t is None:
            self._ssvp_g2t = SsvpG2tService()
        return self._ssvp_g2t

    def _get_wlasl_rule_service(self) -> WlaslRuleRerankService:
        if self._wlasl_rule_rerank is None:
            self._wlasl_rule_rerank = WlaslRuleRerankService()
        return self._wlasl_rule_rerank

    def recognize_with_top_k(
        self,
        source_path: str,
        top_k: int = 1,
        *,
        backend_override: str | None = None,
    ) -> tuple[str, list[str]]:
        """
        Resolve gesture text from a local video path.

        Phase-1 baseline:
        - If filename stem matches WLASL `video_id`, return mapped gloss.
        - Otherwise fallback to baseline model default label.

        SSVP backends (g2t_backend in gesture_config.yaml):
        - ssvp_manifest: English caption from demo manifest (paired with extracted .pt features).
        - ssvp_wsl: SignT5 generation in WSL when translation_checkpoint is set.
        """
        self._last_meta = ""
        top_k = max(1, int(top_k))
        backend = self._effective_backend(backend_override)
        if not self._skip_g2t_backend:
            if backend == "ssvp_manifest":
                text, meta = self._get_ssvp_service().translate_manifest(source_path)
                self._last_meta = meta
                return text, [text][:top_k]
            if backend == "ssvp_wsl":
                text, meta = self._get_ssvp_service().translate_wsl(source_path)
                self._last_meta = meta
                return text, [text][:top_k]
            if backend == "wlasl_rule_rerank":
                try:
                    if Path(source_path).is_file():
                        text, top, meta = self._get_wlasl_rule_service().predict_top_k(source_path, top_k=top_k)
                        self._last_meta = meta
                        return text, top[:top_k]
                    self._last_meta = "backend=wlasl_rule_rerank | fallback=legacy | reason=missing_source"
                except Exception as e:
                    self._last_meta = f"backend=wlasl_rule_rerank | fallback=legacy | reason={e}"
            elif backend != "legacy":
                self._last_meta = f"backend={backend} | fallback=legacy | reason=unsupported_backend"

        p = Path(source_path)
        self._ensure_videoid_map()
        video_id = p.stem
        mapped = (GestureService._videoid_to_label or {}).get(video_id)

        if self._inference_mode == "lookup":
            label = mapped or "unknown_gesture"
            top = [label]
            return label, top[:top_k]

        # model / auto modes use preprocessing + model inference
        try:
            payload = preprocess_video(
                source_path,
                sequence_length=int(self._cfg.get("sequence_length", 32)),
                input_size=int(self._cfg.get("input_size", 224)),
            )
            model_top = self._model.predict_top_k(payload, k=top_k)
        except FileNotFoundError:
            model_top = [self._model.predict({})]
        model_text = model_top[0] if model_top else "unknown_gesture"
        if self._inference_mode == "model":
            return model_text, model_top
        # auto: prefer exact lookup when available, fallback to model baseline
        if mapped:
            merged = [mapped] + [x for x in model_top if x != mapped]
            return mapped, merged[:top_k]
        return model_text, model_top

    def recognize_to_text(self, source_path: str, *, backend_override: str | None = None) -> str:
        text, _ = self.recognize_with_top_k(source_path, top_k=1, backend_override=backend_override)
        return text
