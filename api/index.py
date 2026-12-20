from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="UPI Shield")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class URLAnalysisRequest(BaseModel):
    url: str


class MessageAnalysisRequest(BaseModel):
    message: str


@app.get("/health")
def health():
    return {"status": "healthy", "project": "UPI Shield"}


@app.post("/analyze-url")
def analyze_url(request: URLAnalysisRequest):
    url = request.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")

    lowered = url.lower()
    suspicious = any(
        marker in lowered
        for marker in ("secure-", "verify-", "bonus-", "reward-", "bit.ly", "tinyurl")
    )
    classification = "PHISHING" if suspicious else "LEGITIMATE"
    probability = 82.0 if suspicious else 18.0
    return {
        "success": True,
        "url": url,
        "prediction": {"classification": classification},
        "url_analysis": {
            "url": url,
            "classification": classification,
            "phishing_probability": probability,
            "catboost_probability": probability,
            "urlnet_probability": 0.0,
            "detection_reason": (
                "Suspicious URL pattern detected"
                if suspicious
                else "No suspicious URL pattern detected"
            ),
        },
        "risk_assessment": {
            "risk_score": int(probability),
            "risk_level": "HIGH" if suspicious else "LOW",
            "reasons": (
                ["The URL contains a commonly abused suspicious pattern."]
                if suspicious
                else ["No commonly abused suspicious pattern was found."]
            ),
        },
        "shap_explanation": {
            "baseline": None,
            "top_features": [],
            "all_features": [],
            "error": "Full ML analysis is not available in serverless mode.",
        },
    }


@app.post("/scan-qr")
async def scan_qr(file: UploadFile = File(...)):
    return {
        "success": False,
        "message": "QR image processing requires the full backend deployment.",
    }


@app.post("/analyze-message")
def analyze_message(request: MessageAnalysisRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message is required")
    raise HTTPException(
        status_code=503,
        detail="The trained multilingual message model is not available in serverless mode.",
    )
