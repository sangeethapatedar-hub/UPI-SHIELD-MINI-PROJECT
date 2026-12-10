
import cv2
import os

def decode_qr(image_path):

    # Remove quotation marks if copied from File Explorer
    image_path = image_path.strip().strip('"').strip("'")

    # Convert to absolute path
    image_path = os.path.abspath(image_path)

    print("Checking image path:", image_path)

    # Check whether file exists
    if not os.path.isfile(image_path):
        print("ERROR: Image file does not exist!")
        return None

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print("ERROR: OpenCV could not read this image.")
        return None

    detector = cv2.QRCodeDetector()

    data, points, _ = detector.detectAndDecode(image)

    if not data:
        print("No QR code detected.")
        return None

    print("\nQR CODE DETECTED!")
    print("Extracted content:", data)

    return data


if __name__ == "__main__":

    image_path = input("Enter complete image path: ")

    decode_qr(image_path)
