from pathlib import Path
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from backend.qr_analysis.qr_api import router as qr_router
except ImportError as error:
    raise RuntimeError(
        "Unable to start UPI Shield API: could not import "
        "backend.qr_analysis.qr_api. Check the QR router and "
        "its Python dependencies."
    ) from error


app = FastAPI(title="UPI Shield")

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
cors_origins.extend([
    "https://frontend-alpha-roan-37.vercel.app",
    "https://frontend-sangeethapatedar-hub.vercel.app",
])

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys(cors_origins)),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(qr_router)

FRONTEND_BUILD_DIR = Path(__file__).resolve().parents[1] / "frontend" / "dist"
app.mount(
    "/assets",
    StaticFiles(directory=FRONTEND_BUILD_DIR / "assets", check_dir=False),
    name="assets",
)


class MessageAnalysisRequest(BaseModel):
    message: str


def _detect_message(message):
    model_path = Path(__file__).resolve().parents[1] / "models" / "multilingual_scam_model"
    if not model_path.is_dir():
        raise FileNotFoundError(
            "The trained multilingual message model is not installed."
        )

    from backend.message_detection import detect_message

    return detect_message(message)


def _explain_message(message):
    model_path = Path(__file__).resolve().parents[1] / "models" / "multilingual_scam_model"
    if not model_path.is_dir():
        raise FileNotFoundError(
            "The trained multilingual message model is not installed."
        )

    from backend.message_detection import explain_message

    return explain_message(message)


@app.post("/analyze-message")
def analyze_message(request: MessageAnalysisRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message is required")

    try:
        return _detect_message(request.message)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "The trained multilingual message model is not installed. "
                "See models/MODEL_DOWNLOAD_INSTRUCTIONS.md."
            ),
        ) from error
    except ModuleNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "Message detection dependencies are unavailable. "
                "Install backend/requirements.txt."
            ),
        ) from error


@app.post("/explain-message")
def explain_message(request: MessageAnalysisRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message is required")

    try:
        return _explain_message(request.message)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "The trained multilingual message model is not installed. "
                "See models/MODEL_DOWNLOAD_INSTRUCTIONS.md."
            ),
        ) from error
    except ModuleNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "Message detection dependencies are unavailable. "
                "Install backend/requirements.txt."
            ),
        ) from error


@app.get("/", include_in_schema=False)
async def dashboard():
    index_path = FRONTEND_BUILD_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "UPI Shield API", "docs": "/docs"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "project": "UPI Shield"
    }


@app.get("/{path:path}", include_in_schema=False)
async def frontend_route(path: str):
    index_path = FRONTEND_BUILD_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    raise HTTPException(status_code=404, detail="Not found")
