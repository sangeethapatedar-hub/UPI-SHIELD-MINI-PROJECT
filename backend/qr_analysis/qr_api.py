
import os
import tempfile

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.qr_analysis.qr_pipeline import analyze_qr_image

router = APIRouter()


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
            raise HTTPException(
                status_code=500,
                detail="QR analysis failed"
            ) from error

        if not result.get("success", False):
            raise HTTPException(
                status_code=422,
                detail=result.get(
                    "message",
                    "No readable QR content found"
                )
            )

        return result

    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
