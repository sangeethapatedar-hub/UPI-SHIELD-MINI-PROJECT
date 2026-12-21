
import os
import tempfile
import logging

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.qr_analysis.qr_pipeline import analyze_qr_image, analyze_url as analyze_url_pipeline
from backend.qr_analysis.url_extractor import analyze_content
from backend.qr_analysis.url_classifier import HybridURLClassifier
from backend.qr_analysis.risk_analyser import assess_url_risk

router = APIRouter()
logger = logging.getLogger(__name__)
_url_classifier = None


class URLAnalysisRequest(BaseModel):
    url: str


def _get_url_classifier():
    global _url_classifier
    if _url_classifier is None:
        _url_classifier = HybridURLClassifier()
    return _url_classifier


@router.post("/analyze-url")
async def analyze_url(request: URLAnalysisRequest):
    url = request.url.strip()
    if analyze_content(url).get("type") != "website_url":
        raise HTTPException(status_code=422, detail="No URL found.")

    try:
        result = analyze_url_pipeline(url)
    except Exception as error:
        logger.exception("URL analysis failed for request")
        raise HTTPException(
            status_code=500,
            detail="URL analysis failed",
        ) from error

    return {
        **result,
        "url": url,
        "prediction": result["url_analysis"],
    }


@router.post("/scan-qr")
async def scan_qr(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image"
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False
        ) as temporary_file:
            temporary_file.write(contents)
            temporary_path = temporary_file.name

        try:
            result = analyze_qr_image(temporary_path)
        except Exception as error:
            logger.exception("QR analysis failed for uploaded image")
            raise HTTPException(
                status_code=500,
                detail="QR analysis failed"
            ) from error

        if not result.get("success", False):
            raise HTTPException(
                status_code=422,
                detail=result.get(
                    "message",
                        "No QR found in the uploaded image."
                )
            )

        return result

    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
