
from fastapi import APIRouter, UploadFile, File, HTTPException
import cv2
import numpy as np

router = APIRouter()

@router.post("/scan-qr")
async def scan_qr(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image"
        )

    contents = await file.read()

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    detector = cv2.QRCodeDetector()
    data, points, _ = detector.detectAndDecode(image)

    if not data:
        raise HTTPException(
            status_code=422,
            detail="No QR code detected"
        )

    return {
        "success": True,
        "extracted_content": data
    }
