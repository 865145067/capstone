from pathlib import Path

from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from starlette.responses import HTMLResponse

from api.routes_generation import router as generation_router
from api.routes_gesture import router as gesture_router
from api.routes_session import router as session_router
from api.routes_speech import router as speech_router
from utils.config_loader import load_config

_PROJECT_ROOT = Path(__file__).resolve().parent
_STATIC_DIR = _PROJECT_ROOT / "static"
_SWAGGER_BUNDLE = _STATIC_DIR / "swagger-ui" / "swagger-ui-bundle.js"
_SWAGGER_CSS = _STATIC_DIR / "swagger-ui" / "swagger-ui.css"
# Fallback when static files are missing (e.g. fresh clone without assets)
_SWAGGER_JS_CDN = "https://unpkg.com/swagger-ui-dist@5.11.0/swagger-ui-bundle.js"
_SWAGGER_CSS_CDN = "https://unpkg.com/swagger-ui-dist@5.11.0/swagger-ui.css"


def create_app() -> FastAPI:
    # docs_url=None: serve /docs with locally hosted Swagger UI (avoids blank page when CDN is blocked)
    app = FastAPI(
        title="Multimodal Speech-Gesture API",
        version="0.1.0",
        docs_url=None,
        redoc_url="/redoc",
    )

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/docs", include_in_schema=False)
    async def swagger_ui_html() -> HTMLResponse:
        if _SWAGGER_BUNDLE.is_file() and _SWAGGER_CSS.is_file():
            js_url = "/static/swagger-ui/swagger-ui-bundle.js"
            css_url = "/static/swagger-ui/swagger-ui.css"
        else:
            js_url = _SWAGGER_JS_CDN
            css_url = _SWAGGER_CSS_CDN
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title=app.title + " - Swagger UI",
            swagger_js_url=js_url,
            swagger_css_url=css_url,
        )

    app.include_router(session_router, prefix="/session", tags=["session"])
    app.include_router(gesture_router, prefix="/gesture", tags=["gesture"])
    app.include_router(speech_router, prefix="/speech", tags=["speech"])
    app.include_router(generation_router, prefix="/generation", tags=["generation"])
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    rt = load_config("runtime_config")
    host = str(rt.get("api_host", "127.0.0.1"))
    port = int(rt.get("api_port", 8000))
    uvicorn.run("main:app", host=host, port=port, reload=True)
