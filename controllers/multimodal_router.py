from services.generation_service import GenerationService
from services.gesture_service import GestureService
from services.speech_service import SpeechService
from services.tts_service import TTSService


class MultimodalRouter:
    def __init__(self) -> None:
        self.gesture_service = GestureService()
        self.speech_service = SpeechService()
        self.generation_service = GenerationService()
        self.tts_service = TTSService()

    def gesture_to_text_or_speech(
        self,
        source_path: str,
        return_speech: bool,
        top_k: int = 1,
        gesture_backend: str | None = None,
    ) -> tuple[str, str | None, list[str], str]:
        text, top_candidates = self.gesture_service.recognize_with_top_k(
            source_path,
            top_k=top_k,
            backend_override=gesture_backend,
        )
        speech_path = self.tts_service.synthesize(text) if return_speech else None
        meta = self.gesture_service.last_meta_line()
        return text, speech_path, top_candidates, meta

    def speech_to_text(self, source_path: str) -> str:
        return self.speech_service.transcribe(source_path)

    def text_to_gesture(self, text: str, t2g_backend: str | None = None) -> str:
        return self.generation_service.text_to_gesture_animation(text, backend_override=t2g_backend)

    def last_text_to_gesture_detail(self) -> str:
        return self.generation_service.last_t2g_detail()
