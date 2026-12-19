from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

try:
    from backend.qr_analysis.qr_api import router as qr_router
except ImportError as error:
    raise RuntimeError(
        "Unable to start UPI Shield API: could not import "
        "backend.qr_analysis.qr_api. Check the QR router and "
        "its Python dependencies."
    ) from error


app = FastAPI(title="UPI Shield")

app.include_router(qr_router)

STATIC_DIR = Path(__file__).resolve().parents[1] / "frontend"
if STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")


@app.get("/", include_in_schema=False)
async def dashboard():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "UPI Shield API", "docs": "/docs"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "project": "UPI Shield"
    }
