import os

import cv2
import numpy as np

try:
    from pyzbar.pyzbar import decode as pyzbar_decode
except ImportError:
    pyzbar_decode = None


def _try_pyzbar(image, method):
    if pyzbar_decode is None:
        return None

    try:
        results = pyzbar_decode(image)
        for result in results:
            if result.type == "QRCODE":
                data = result.data.decode("utf-8", errors="replace")
                if data:
                    print("\nQR CODE DETECTED!")
                    print("Decoder: Pyzbar")
                    print("Method:", method)
                    print("Extracted content:", data)
                    return data
    except Exception as error:
        print("Decoding error:", error)
    return None


def _try_opencv(detector, image, method):
    try:
        data, _, _ = detector.detectAndDecode(image)
        if data:
            print("\nQR CODE DETECTED!")
            print("Decoder: OpenCV")
            print("Method:", method)
            print("Extracted content:", data)
            return data
    except cv2.error:
        pass
    return None


def _load_bgr_image(image_path):
    raw = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.shape[2] == 4:
        # Composite transparent QR PNGs onto a white background.
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        bgr = raw[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        composited = bgr * alpha + white * (1.0 - alpha)
        return composited.astype(np.uint8)
    return raw[:, :, :3]


def _add_quiet_zone(image, border=32):
    value = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.copyMakeBorder(
        image,
        border,
        border,
        border,
        border,
        cv2.BORDER_CONSTANT,
        value=value,
    )


def decode_qr(image_path):
    image_path = image_path.strip().strip('"').strip("'")
    image_path = os.path.abspath(image_path)

    print("Checking image path:", image_path)

    if not os.path.isfile(image_path):
        print("ERROR: Image does not exist.")
        return None

    image = _load_bgr_image(image_path)
    if image is None:
        print("ERROR: Cannot read image.")
        return None

    height, width = image.shape[:2]
    print("Image dimensions:", width, "x", height)

    detector = cv2.QRCodeDetector()

    # Fast pass on original image
    data = _try_opencv(detector, image, "Original")
    if data:
        return data
    data = _try_pyzbar(image, "Original")
    if data:
        return data

    # Add white quiet-zone padding for tightly cropped QR images
    padded_bgr = _add_quiet_zone(image, border=32)
    gray = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2GRAY)
    inverted = cv2.bitwise_not(gray)

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_inv = cv2.threshold(
        inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, blur_otsu = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )

    candidates = [
        ("Padded Grayscale", gray),
        ("Padded Inverted", inverted),
        ("Otsu threshold", otsu),
        ("Inverted Otsu threshold", otsu_inv),
        ("Blurred Otsu threshold", blur_otsu),
        ("CLAHE contrast", clahe),
        ("Adaptive threshold", adaptive),
    ]

    min_dim = min(height, width)
    max_dim = max(height, width)
    if min_dim < 600:
        candidates.extend([
            (
                "Upscaled 2x",
                cv2.resize(
                    gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
                ),
            ),
            (
                "Upscaled 3x",
                cv2.resize(
                    gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC
                ),
            ),
            (
                "Inverted Upscaled 2x",
                cv2.resize(
                    inverted, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
                ),
            ),
        ])
    elif max_dim > 1600:
        scale = 1200.0 / max_dim
        candidates.extend([
            (
                "Downscaled Grayscale",
                cv2.resize(
                    gray,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                ),
            ),
            (
                "Downscaled Inverted",
                cv2.resize(
                    inverted,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                ),
            ),
        ])

    for name, processed in candidates:
        data = _try_pyzbar(processed, name)
        if data:
            return data
        data = _try_opencv(detector, processed, name)
        if data:
            return data

    # Fallback: try 90/180/270 rotations on key candidates
    for name, processed in (
        ("Grayscale", gray),
        ("Inverted", inverted),
        ("Otsu threshold", otsu),
    ):
        for angle in (90, 180, 270):
            rotated = np.rot90(processed, k=angle // 90)
            data = _try_pyzbar(rotated, f"{name}, rotation {angle}")
            if data:
                return data
            data = _try_opencv(detector, rotated, f"{name}, rotation {angle}")
            if data:
                return data

    print("\nNo readable QR code found after all attempts.")
    return None


if __name__ == "__main__":
    image_path = input("Enter complete image path: ")
    decode_qr(image_path)
