
from backend.qr_analysis.qr_decoder import decode_qr
from backend.qr_analysis.url_extractor import analyze_content
from backend.qr_analysis.url_classifier import HybridURLClassifier
from backend.qr_analysis.risk_analyser import assess_url_risk


def analyze_qr_image(image_path):

    # Step 1: Decode QR image
    content = decode_qr(image_path)

    if not content:
        return {
            "success": False,
            "message": "No QR content found."
        }

    # Step 2: Identify QR content
    extracted = analyze_content(content)

    print("\n========== QR ANALYSIS ==========")
    print("QR Type:", extracted.get("type"))

    # Step 3: Website URL analysis
    if extracted.get("type") == "website_url":

        url = extracted["url"]

        print("Extracted URL:", url)

        classifier = HybridURLClassifier()
        prediction = classifier.predict(url)

        # Step 4: Risk assessment
        risk = assess_url_risk(prediction)

        result = {
            "success": True,
            "qr_type": "website_url",
            "extracted_content": extracted,
            "url_analysis": prediction,
            "risk_assessment": risk
        }

    # Step 5: UPI payment QR
    elif extracted.get("type") == "upi_payment":

        result = {
            "success": True,
            "qr_type": "upi_payment",
            "extracted_content": extracted,
            "message": (
                "UPI payment QR detected. "
                "Recipient verification is not yet implemented."
            ),
            "risk_assessment": {
                "risk_score": None,
                "risk_level": "UNASSESSED",
                "reasons": [
                    "UPI recipient identity has not been verified."
                ],
                "recommendation": (
                    "Verify the recipient name and UPI ID "
                    "in your payment app before authorizing payment."
                )
            }
        }

    else:

        result = {
            "success": True,
            "qr_type": extracted.get("type", "unknown"),
            "extracted_content": extracted,
            "risk_assessment": {
                "risk_score": None,
                "risk_level": "UNASSESSED",
                "reasons": [
                    "This QR payload type is not yet supported "
                    "by the risk engine."
                ],
                "recommendation": "Do not act on unverified content."
            }
        }

    print("\n========== FINAL RISK REPORT ==========")
    print(result["risk_assessment"])

    return result


if __name__ == "__main__":

    image_path = input(
        "Enter complete QR image path: "
    ).strip()

    analyze_qr_image(image_path)
