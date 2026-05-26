from fastapi import APIRouter

from api.schemas import GestureRequest, GestureResponse
from controllers.multimodal_router import MultimodalRouter

router = APIRouter()
_router = MultimodalRouter()


@router.post("/to_text", response_model=GestureResponse)
def gesture_to_text(payload: GestureRequest) -> GestureResponse:
    text, speech_path, top_candidates, meta = _router.gesture_to_text_or_speech(
        payload.source_path,
        payload.return_speech,
        top_k=payload.top_k,
        gesture_backend=payload.gesture_backend,
    )
    return GestureResponse(text=text, speech_path=speech_path, top_candidates=top_candidates, meta=meta or None)
