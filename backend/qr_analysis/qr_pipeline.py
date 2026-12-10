
from backend.qr_analysis.qr_decoder import decode_qr
from backend.qr_analysis.url_extractor import analyze_content


def analyze_qr_image(image_path):

    # Step 1: Decode QR image
    content = decode_qr(image_path)

    if not content:
        print("No QR content found.")
        return

    # Step 2: Identify QR content type
    result = analyze_content(content)

    print("\n========== QR ANALYSIS RESULT ==========")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("========================================")


if __name__ == "__main__":

    image_path = input("Enter complete QR image path: ")
    analyze_qr_image(image_path)
