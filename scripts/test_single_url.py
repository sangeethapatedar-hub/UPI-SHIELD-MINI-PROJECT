"""Run the configured local URL classifier and risk analysis on one typed URL."""

import pickle
import sys
from pathlib import Path
from urllib.parse import urlsplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _normalize_and_validate_url(raw_input):
    from backend.qr_analysis.url_extractor import analyze_content

    value = str(raw_input).strip()
    if not value or any(character.isspace() for character in value):
        raise ValueError("Enter a non-empty URL without embedded whitespace.")

    extracted = analyze_content(value)
    if extracted.get("type") != "website_url":
        raise ValueError(
            "Enter a valid website URL (e.g., https://google.com or google.com)."
        )

    url = extracted["url"]
    try:
        parsed = urlsplit(url)
        _ = parsed.port
    except ValueError as error:
        raise ValueError(f"Malformed URL: {error}") from error

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("URL must use http:// or https://.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must include a hostname.")

    return url


def main():
    try:
        raw_url = input("Enter URL to analyze locally: ").strip()
    except EOFError:
        print("No URL was entered.", file=sys.stderr)
        return 2

    try:
        url = _normalize_and_validate_url(raw_url)
    except ValueError as error:
        print(f"Invalid URL: {error}", file=sys.stderr)
        return 2

    try:
        from catboost import CatBoostError

        from backend.qr_analysis.risk_analyser import assess_url_risk
        from backend.qr_analysis.url_classifier import (
            CATBOOST_PATH,
            HybridURLClassifier,
        )
        from backend.threat_intelligence.openphish import check_phishing_url
    except (ImportError, OSError) as error:
        print(
            f"Classifier dependency import failed: "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1

    try:
        classifier = HybridURLClassifier()
    except (
        AttributeError,
        CatBoostError,
        EOFError,
        FileNotFoundError,
        ImportError,
        KeyError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(
            f"Could not load the configured URL models: "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1

    try:
        prediction = classifier.predict(url)
        threat_result = check_phishing_url(url)
        risk = assess_url_risk(prediction)
    except (
        CatBoostError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(
            f"URL classification failed: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1

    if threat_result.get("status") == "KNOWN_PHISHING":
        prediction["classification"] = "PHISHING"
        risk["risk_score"] = 100
        risk["risk_level"] = "HIGH"
        risk["reasons"].append(
            "URL matched a known phishing URL in OpenPhish."
        )
        risk["recommendation"] = (
            "Do not open this link. It is listed as a known phishing URL."
        )

    classification = prediction["classification"].title()
    risk["prediction"] = classification

    print("\n========== URL PREDICTION & RISK ANALYSIS ==========")
    print(f"URL: {url}")
    print(f"Prediction: {classification}")
    print(f"Risk Score: {risk['risk_score']}/100 ({risk['risk_level']})")
    print(f"Overall Phishing Probability: {prediction['phishing_probability']}%")
    print(f"  - CatBoost Probability: {prediction.get('catboost_probability')}%")
    print(f"  - URLNet Probability: {prediction.get('urlnet_probability')}%")
    print(f"Detection Summary: {prediction.get('detection_reason')}")
    shap_result = prediction.get("shap_explanation") or {}
    if shap_result.get("top_features"):
        print("Top CatBoost SHAP Features:")
        for item in shap_result["top_features"]:
            print(
                f"  - {item['feature']} = {item['actual_value']}: "
                f"{item['shap_value']:+.6f} ({item['direction']})"
            )
    print(f"Threat Intelligence (OpenPhish): {threat_result.get('status')}")
    print("Risk Reasons:")
    for reason in risk["reasons"]:
        print(f"  - {reason}")
    print(f"Recommendation: {risk['recommendation']}")
    print(f"Configured CatBoost model: {CATBOOST_PATH}")
    print("====================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
