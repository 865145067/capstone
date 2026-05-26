from fastapi import APIRouter, File, HTTPException, UploadFile
from pathlib import Path
import uuid

from api.schemas import SpeechRequest, SpeechResponse
from controllers.multimodal_router import MultimodalRouter

router = APIRouter()
_router = MultimodalRouter()


@router.post("/to_text", response_model=SpeechResponse)
def speech_to_text(payload: SpeechRequest) -> SpeechResponse:
    try:
        text = _router.speech_to_text(payload.source_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SpeechResponse(text=text)


@router.post("/to_text_upload", response_model=SpeechResponse)
async def speech_to_text_upload(file: UploadFile = File(...)) -> SpeechResponse:
    """
    Upload an audio chunk and transcribe it with Whisper.
    Useful for building a real-time pipeline when the frontend sends audio blobs.
    """
    # Save uploaded bytes to a file so Whisper can decode it.
    # For streaming-from-microphone we avoid this path and use numpy waveform directly.
    suffix = Path(file.filename).suffix or ".wav"
    out_path = Path("artifacts/exports") / f"upload_{uuid.uuid4().hex}{suffix}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = await file.read()
    out_path.write_bytes(data)

    try:
        text = _router.speech_to_text(str(out_path))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SpeechResponse(text=text)
