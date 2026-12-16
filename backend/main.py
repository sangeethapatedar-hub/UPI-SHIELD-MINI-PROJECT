from fastapi import FastAPI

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


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "project": "UPI Shield"
    }
