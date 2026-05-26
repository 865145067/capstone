from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "speech_config.yaml"


def _load_config() -> dict[str, Any]:
    if not _CONFIG_PATH.is_file():
        return {}
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _map_whisper_size(name: str) -> str:
    raw = (name or "base").strip().lower()
    if raw.startswith("whisper_"):
        raw = raw.replace("whisper_", "", 1)
    allowed = (
        "tiny",
        "base",
        "small",
        "medium",
        "large",
        "large-v2",
        "large-v3",
    )
    if raw in allowed:
        return raw
    legacy = {
        "tiny": "tiny",
        "base": "base",
        "small": "small",
        "medium": "medium",
        "large": "large",
        "large_v2": "large-v2",
        "large_v3": "large-v3",
    }
    return legacy.get(raw, "base")


class WhisperASR:
    """Lazy-loaded OpenAI Whisper model for speech-to-text."""

    _instance: WhisperASR | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._model: Any = None
        self._model_size: str | None = None
        self._device: str | None = None

    @classmethod
    def get(cls) -> WhisperASR:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _ensure_model(self) -> Any:
        cfg = _load_config()
        wanted = _map_whisper_size(str(cfg.get("model_name", "whisper_base")))
        device = self._resolve_device(cfg)
        if self._model is not None and self._model_size == wanted and self._device == device:
            return self._model

        import whisper

        self._model = whisper.load_model(wanted, device=device)
        self._model_size = wanted
        self._device = device
        return self._model

    def _resolve_device(self, cfg: dict[str, Any]) -> str:
        import torch

        raw = str(cfg.get("device", "auto")).strip().lower()
        if raw == "auto":
            raw = "cuda" if torch.cuda.is_available() else "cpu"
        if raw == "cuda":
            if not torch.cuda.is_available():
                return "cpu"
            try:
                _ = torch.zeros((1,), device="cuda")
                return "cuda"
            except Exception:
                return "cpu"
        return "cpu"

    def _build_transcribe_kwargs(self) -> dict[str, Any]:
        cfg = _load_config()
        lang = cfg.get("language")
        transcribe_kw: dict[str, Any] = {}
        if lang and str(lang).lower() not in ("auto", "none", ""):
            transcribe_kw["language"] = str(lang).lower()
        if self._device != "cuda":
            transcribe_kw["fp16"] = False
        return transcribe_kw

    def transcribe_audio(self, audio: np.ndarray, sample_rate: int) -> str:
        """
        Transcribe in-memory audio waveform (mono, float) without requiring ffmpeg.

        Whisper expects 16kHz audio waveform; we resample using numpy interpolation.
        """
        if sample_rate <= 0:
            raise ValueError(f"Invalid sample_rate: {sample_rate}")

        if audio is None:
            return ""

        audio_np = np.asarray(audio)
        # Convert to mono if multi-channel: average across channels.
        if audio_np.ndim == 2:
            audio_np = audio_np.mean(axis=0)
        audio_np = audio_np.astype(np.float32, copy=False)

        # If audio is integer-like, normalize to [-1, 1].
        if np.issubdtype(audio_np.dtype, np.integer):
            # int16 is most common; normalize by max int for safety.
            max_abs = max(1, np.iinfo(audio_np.dtype).max)
            audio_np = audio_np / float(max_abs)
        else:
            audio_np = np.clip(audio_np, -1.0, 1.0)

        target_sr = 16000
        if sample_rate != target_sr:
            # Linear resampling; good enough for a real-time demo scaffold.
            n = audio_np.shape[-1]
            if n <= 1:
                return ""
            new_n = int(round(n * target_sr / sample_rate))
            if new_n <= 1:
                return ""
            x_old = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, new_n, endpoint=False, dtype=np.float32)
            audio_np = np.interp(x_new, x_old, audio_np).astype(np.float32)

        model = self._ensure_model()
        transcribe_kw = self._build_transcribe_kwargs()
        result = model.transcribe(audio_np, **transcribe_kw)
        return (result.get("text") or "").strip()

    def transcribe(self, audio_path: str | Path) -> str:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path.resolve()}")

        model = self._ensure_model()
        transcribe_kw = self._build_transcribe_kwargs()

        result = model.transcribe(str(path), **transcribe_kw)
        return (result.get("text") or "").strip()


class ASRModel:
    """Backward-compatible alias; delegates to Whisper."""

    def transcribe(self, audio_path: str) -> str:
        return WhisperASR.get().transcribe(audio_path)

    def transcribe_audio(self, audio: np.ndarray, sample_rate: int) -> str:
        return WhisperASR.get().transcribe_audio(audio, sample_rate)
