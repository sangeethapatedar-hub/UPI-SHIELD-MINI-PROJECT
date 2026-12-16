
import cv2
import os


image_path = input("Enter image path: ").strip().strip('"')

image = cv2.imread(image_path)

if image is None:
    print("Could not load image.")
    raise SystemExit

height, width = image.shape[:2]

print("Image size:", width, "x", height)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Grayscale minimum:", gray.min())
print("Grayscale maximum:", gray.max())
print("Grayscale contrast:", gray.std())

detector = cv2.QRCodeDetector()

# Try locating QR geometry without decoding.
for scale in [1, 2, 3, 4]:

    resized = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    found, points = detector.detect(resized)

    print(
        f"Scale {scale}x:",
        "QR found" if found else "QR not found"
    )

    if found:
        print("Detected points:", points)
        break

# Save an enlarged grayscale inspection image.
output_path = "phonepe_qr_inspection.png"

cv2.imwrite(
    output_path,
    cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )
)

print("Inspection image saved:", output_path)
from pyzbar.pyzbar import decode

# Try inverted grayscale image
inverted = cv2.bitwise_not(gray)

# Try enlarged inverted image
inverted_large = cv2.resize(
    inverted,
    None,
    fx=3,
    fy=3,
    interpolation=cv2.INTER_CUBIC
)

for name, test_image in [
    ("Inverted", inverted),
    ("Inverted enlarged", inverted_large)
]:
    results = decode(test_image)

    print(name, "results:", [
        item.data.decode("utf-8", errors="replace")
        for item in results
    ])
