from pydantic import BaseModel, Field


class GestureRequest(BaseModel):
    source_path: str = Field(..., description="Path to input gesture video/image")
    return_speech: bool = Field(default=False, description="Whether to synthesize TTS")
    top_k: int = Field(default=1, ge=1, le=10, description="Return top-k gesture candidates")
    gesture_backend: str | None = Field(
        default=None,
        description="Optional G2T backend override: wlasl_rule_rerank | ssvp_manifest | ssvp_wsl | legacy",
    )


class GestureResponse(BaseModel):
    text: str
    speech_path: str | None = None
    top_candidates: list[str] | None = None
    meta: str | None = Field(default=None, description="G2T backend notes (SSVP manifest vs model)")


class SpeechRequest(BaseModel):
    source_path: str = Field(..., description="Path to input speech audio")


class SpeechResponse(BaseModel):
    text: str


class GenerationRequest(BaseModel):
    text: str = Field(..., description="Input text to render as sign-like animation")


class GenerationResponse(BaseModel):
    animation_path: str


class HealthResponse(BaseModel):
    status: str
    message: str
