from fastapi import APIRouter

from api.schemas import GenerationRequest, GenerationResponse
from controllers.multimodal_router import MultimodalRouter

router = APIRouter()
_router = MultimodalRouter()


@router.post("/text_to_gesture", response_model=GenerationResponse)
def text_to_gesture(payload: GenerationRequest) -> GenerationResponse:
    animation_path = _router.text_to_gesture(payload.text)
    return GenerationResponse(animation_path=animation_path)
