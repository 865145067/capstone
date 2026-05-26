from controllers.multimodal_router import MultimodalRouter


def test_router_basic_flow() -> None:
    router = MultimodalRouter()
    text, speech, top, meta = router.gesture_to_text_or_speech("dummy.mp4", True)
    assert text
    assert speech is not None
    assert isinstance(top, list)
    assert isinstance(meta, str)
