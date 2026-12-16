"""Run the configured local URL classifier on one typed URL."""

import pickle
import sys
from pathlib import Path
from urllib.parse import urlsplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _validate_url(url):
    if not url or any(character.isspace() for character in url):
        raise ValueError("Enter a non-empty URL without embedded whitespace.")

    try:
        parsed = urlsplit(url)
        _ = parsed.port
    except ValueError as error:
        raise ValueError(f"Malformed URL: {error}") from error

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("URL must use http:// or https://.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must include a hostname.")


def main():
    try:
        url = input("Enter URL to analyze locally: ").strip()
    except EOFError:
        print("No URL was entered.", file=sys.stderr)
        return 2

    try:
        _validate_url(url)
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

    classification = prediction["classification"].title()
    print(f"\nPrediction: {classification}")
    print(
        "Project risk score: "
        f"{risk['risk_score']}/100 ({risk['risk_level']})"
    )
    print(
        "Phishing probability: "
        f"{prediction['phishing_probability']}%"
    )
    print(f"Configured CatBoost model: {CATBOOST_PATH}")
    print("Risk score is a project heuristic, not a calibrated probability.")
    print("The URL was analyzed locally; it was not visited.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
