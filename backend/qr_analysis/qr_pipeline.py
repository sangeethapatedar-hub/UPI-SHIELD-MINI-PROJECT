from functools import lru_cache

from backend.qr_analysis.qr_decoder import decode_qr
from backend.qr_analysis.url_extractor import analyze_content
from backend.qr_analysis.url_classifier import HybridURLClassifier
from backend.qr_analysis.risk_analyser import assess_url_risk
from backend.qr_analysis.upi_risk_analyser import assess_upi_risk

from backend.threat_intelligence.openphish import check_phishing_url


@lru_cache(maxsize=1)
def _get_url_classifier():
    return HybridURLClassifier()


def analyze_qr_image(image_path):

    # STEP 1: Decode QR image
    content = decode_qr(image_path)

    if not content:
        return {
            "success": False,
            "message": "No readable QR content found.",
        }

    # STEP 2: Identify QR content
    extracted = analyze_content(content)
    qr_type = extracted.get("type")

    print("\n========== QR ANALYSIS ==========")
    print("QR Type:", qr_type)

    # ==================================================
    # CASE 1: WEBSITE URL QR
    # ==================================================
    if qr_type == "website_url":
        url = extracted["url"]
        print("Extracted URL:", url)

        # STEP 3: Local ML classification
        classifier = _get_url_classifier()
        prediction = classifier.predict(url)

        # STEP 4: OpenPhish threat intelligence
        threat_result = check_phishing_url(url)

        # STEP 5: Initial ML risk assessment
        risk = assess_url_risk(prediction)

        # STEP 6: Escalate risk for confirmed phishing match
        if threat_result.get("status") == "KNOWN_PHISHING":
            prediction["classification"] = "PHISHING"
            risk["risk_score"] = 100
            risk["risk_level"] = "HIGH"
            risk["reasons"].append(
                "URL matched a known phishing URL in OpenPhish."
            )
            risk["recommendation"] = (
                "Do not open this link. "
                "It is listed as a known phishing URL."
            )

        prediction_label = (
            "Phishing"
            if prediction.get("classification") == "PHISHING"
            else "Legitimate"
        )
        risk["prediction"] = prediction_label

        result = {
            "success": True,
            "qr_type": "website_url",
            "prediction": prediction_label,
            "extracted_content": extracted,
            "url_analysis": prediction,
            "threat_intelligence": threat_result,
            "risk_assessment": risk,
        }

    # ==================================================
    # CASE 2: UPI PAYMENT QR
    # ==================================================
    elif qr_type == "upi_payment":
        print("UPI ID:", extracted.get("upi_id"))
        print("Payee:", extracted.get("payee_name"))
        print("Amount:", extracted.get("amount"))

        # STEP 3: UPI payment risk assessment
        upi_risk = assess_upi_risk(extracted)

        result = {
            "success": True,
            "qr_type": "upi_payment",
            "extracted_content": extracted,
            "upi_analysis": {
                "upi_id": extracted.get("upi_id"),
                "payee_name": extracted.get("payee_name"),
                "amount": extracted.get("amount"),
                "currency": extracted.get("currency"),
                "transaction_note": extracted.get("transaction_note"),
                "validation": extracted.get("validation"),
            },
            "risk_assessment": upi_risk,
        }

    # ==================================================
    # CASE 3: OTHER URI
    # ==================================================
    elif qr_type == "other_uri":
        result = {
            "success": True,
            "qr_type": "other_uri",
            "extracted_content": extracted,
            "risk_assessment": {
                "risk_score": None,
                "risk_level": "UNASSESSED",
                "reasons": ["Unsupported URI scheme."],
                "recommendation": "Do not interact with unverified content.",
            },
        }

    # ==================================================
    # CASE 4: ORDINARY TEXT
    # ==================================================
    else:
        result = {
            "success": True,
            "qr_type": qr_type,
            "extracted_content": extracted,
            "risk_assessment": {
                "risk_score": None,
                "risk_level": "UNASSESSED",
                "reasons": [
                    "QR content is not currently supported "
                    "by the risk engine."
                ],
                "recommendation": "Do not act on unverified content.",
            },
        }

    # STEP 7: Print final report
    risk_report = result["risk_assessment"]
    print("\n========== FINAL PREDICTION & RISK REPORT ==========")
    if "prediction" in result:
        print("Prediction:", result["prediction"])
    print(
        f"Risk Score: {risk_report.get('risk_score')} "
        f"({risk_report.get('risk_level')})"
    )
    print("Reasons:", risk_report.get("reasons"))
    print("Recommendation:", risk_report.get("recommendation"))
    print("====================================================")

    return result


if __name__ == "__main__":
    image_path = input("Enter complete QR image path: ").strip()
    result = analyze_qr_image(image_path)

    print("\n========== COMPLETE RESULT ==========")
    print(result)
