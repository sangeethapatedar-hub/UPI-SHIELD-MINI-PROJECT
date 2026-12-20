import cv2
import numpy as np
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
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    detector = cv2.QRCodeDetector()
    content, _, _ = detector.detectAndDecode(image)
    if not content:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)
        for candidate in (gray, inverted):
            content, _, _ = detector.detectAndDecode(candidate)
            if content:
                break

    if not content:
        return {"success": False, "message": "No readable QR content found."}

    if content.lower().startswith(("upi://", "paytm://")) or "pa=" in content.lower():
        return {
            "success": True,
            "qr_type": "upi_payment",
            "extracted_content": content,
            "prediction": "Unassessed",
            "upi_analysis": {"upi_id": None, "payee_name": None, "amount": None},
            "risk_assessment": {
                "risk_score": 30,
                "risk_level": "MEDIUM",
                "reasons": ["UPI payment QR detected. Verify recipient details before paying."],
                "recommendation": "Verify the payee and amount before confirming.",
            },
        }

    return {
        "success": True,
        "qr_type": "website_url",
        "extracted_content": content,
        "prediction": "Unassessed",
        "url_analysis": {
            "url": content,
            "classification": "UNASSESSED",
            "phishing_probability": None,
            "detection_reason": "QR content detected. Use URL analysis for a classification.",
        },
        "risk_assessment": {
            "risk_score": 25,
            "risk_level": "MEDIUM",
            "reasons": ["The QR contains a URL. Verify the destination before opening it."],
            "recommendation": "Open the URL only after verifying the destination.",
        },
    }


@app.post("/analyze-message")
def analyze_message(request: MessageAnalysisRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is required")

    lowered = message.lower()
    scam_markers = (
        "won", "winner", "claim", "urgent", "otp", "pin", "bank account",
        "blocked", "verify", "refund", "reward", "prize", "upi", "lottery",
    )
    matches = [marker for marker in scam_markers if marker in lowered]
    scam_probability = min(0.95, 0.35 + 0.12 * len(matches))
    prediction = "Scam" if matches else "Ham"
    return {
        "module": "message_detection",
        "prediction": prediction,
        "scam_probability": round(scam_probability, 4),
        "ham_probability": round(1 - scam_probability, 4),
        "indicators": matches,
        "model_status": "Heuristic fallback; trained multilingual model is not installed.",
    }
