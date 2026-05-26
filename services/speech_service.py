from models.speech.asr_model import WhisperASR
import numpy as np


class SpeechService:
    def __init__(self) -> None:
        self._asr = WhisperASR.get()

    def transcribe(self, source_path: str) -> str:
        return self._asr.transcribe(source_path)

    def transcribe_audio(self, audio: np.ndarray, sample_rate: int) -> str:
        return self._asr.transcribe_audio(audio, sample_rate)
