import cv2
import numpy as np
from pathlib import Path
import pytest

from backend.qr_analysis.qr_decoder import decode_qr
from backend.qr_analysis import qr_pipeline
from backend.qr_analysis.qr_pipeline import analyze_qr_image
from backend.qr_analysis.risk_analyser import assess_url_risk
from backend.qr_analysis.upi_risk_analyser import assess_upi_risk
from backend.qr_analysis.url_classifier import HybridURLClassifier
from backend.qr_analysis.url_extractor import analyze_content
from backend.urlnet.predict import URLNetPredictor


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_QR = (
    ROOT
    / "datasets"
    / "QR Images"
    / "benign_qr_images_500"
    / "qr_0_benign_images.png"
)
SAMPLE_MALICIOUS_QR = (
    ROOT
    / "datasets"
    / "QR Images"
    / "malicious_qr_images_500"
    / "qr_0_malicious_images.png"
)


def test_decode_qr_handles_cropped_inverted_rgba_and_rotated(tmp_path):
    gray = cv2.imread(str(SAMPLE_QR), cv2.IMREAD_GRAYSCALE)
    assert gray is not None

    ys, xs = np.where(gray < 128)
    cropped = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    inverted = cv2.bitwise_not(gray)
    rotated = np.rot90(gray)

    rgba = np.zeros((gray.shape[0], gray.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 3] = np.where(gray < 128, 255, 0)

    for name, arr in (
        ("cropped.png", cropped),
        ("inverted.png", inverted),
        ("rotated.png", rotated),
        ("rgba.png", rgba),
    ):
        path = tmp_path / name
        assert cv2.imwrite(str(path), arr)
        assert decode_qr(str(path)) == "https://data.worldbank.org/"


def test_url_extractor_normalizes_bare_domains_and_preserves_text():
    bare = analyze_content("google.com")
    assert bare["type"] == "website_url"
    assert bare["url"] == "https://google.com"

    bare_path = analyze_content("github.com/login")
    assert bare_path["type"] == "website_url"
    assert bare_path["url"] == "https://github.com/login"

    txt = analyze_content("Hello world")
    assert txt["type"] == "text"

    filename = analyze_content("readme.txt")
    assert filename["type"] == "text"


def test_hybrid_and_urlnet_classify_real_world_and_phishing_urls():
    hybrid = HybridURLClassifier()
    urlnet = URLNetPredictor()

    for legit_url in (
        "https://google.com",
        "https://google.com/",
        "https://www.google.com/",
        "https://wikipedia.org/",
        "https://data.worldbank.org/",
        "https://phonepe.com/",
    ):
        pred = hybrid.predict(legit_url)
        risk = assess_url_risk(pred)
        unet_pred = urlnet.predict(legit_url)
        assert pred["classification"] == "LEGITIMATE", legit_url
        assert risk["risk_level"] == "LOW", (legit_url, risk)
        assert unet_pred["classification"] == "LEGITIMATE", legit_url

    for phish_url in (
        "http://mobildeniz2025firsatlari.duckdns.org/",
        "https://app--sso--robinhood---com.webflow.io/",
        "https://claim.usualrewards.sbs/?naps",
        "http://192.168.1.1/upi/verify-account",
        "http://mitamskmask_lgoinm.godaddysites.com/",
    ):
        pred = hybrid.predict(phish_url)
        risk = assess_url_risk(pred)
        unet_pred = urlnet.predict(phish_url)
        assert pred["classification"] == "PHISHING", phish_url
        assert risk["risk_level"] == "HIGH", (phish_url, risk)
        assert unet_pred["classification"] == "PHISHING", phish_url


def test_shap_explanation_matches_catboost_for_legitimate_and_phishing_urls():
    hybrid = HybridURLClassifier()

    for url, expected_class in (
        ("https://google.com", "LEGITIMATE"),
        ("http://mobildeniz2025firsatlari.duckdns.org/", "PHISHING"),
    ):
        prediction = hybrid.predict(url)
        shap_result = prediction["shap_explanation"]

        assert prediction["classification"] == expected_class
        assert shap_result["error"] is None
        assert len(shap_result["top_features"]) == 5
        assert len(shap_result["all_features"]) == len(
            hybrid.feature_names
        )
        assert all(
            "feature" in item
            and "actual_value" in item
            and "shap_value" in item
            and "direction" in item
            and "explanation" in item
            for item in shap_result["top_features"]
        )

        absolute_values = [
            abs(item["shap_value"])
            for item in shap_result["all_features"]
        ]
        assert absolute_values == sorted(absolute_values, reverse=True)


def test_arbitrary_real_world_urls_receive_live_shap():
    hybrid = HybridURLClassifier()

    arbitrary_urls = (
        "https://www.microsoft.com/en-us/",
        "https://account--verification-secure.example-top.com/login",
    )
    for url in arbitrary_urls:
        prediction = hybrid.predict(url)
        shap_result = prediction["shap_explanation"]
        assert prediction["classification"] in {"LEGITIMATE", "PHISHING"}
        assert shap_result["error"] is None
        assert len(shap_result["top_features"]) == 5
        assert shap_result["baseline"] is not None

def test_qr_pipeline_includes_prediction_and_risk_analysis():
    benign = analyze_qr_image(str(SAMPLE_QR))
    assert benign["success"] is True
    assert benign["prediction"] == "Legitimate"
    assert benign["shap_headline"] == (
        "SHAP - Why was this URL considered legitimate?"
    )
    assert benign["shap_explanation"]["top_features"]
    assert benign["shap_summary"]
    assert benign["risk_assessment"]["prediction"] == "Legitimate"
    assert benign["risk_assessment"]["risk_level"] == "LOW"
    assert benign["risk_assessment"]["reasons"]
    assert benign["risk_assessment"]["recommendation"]

    malicious = analyze_qr_image(str(SAMPLE_MALICIOUS_QR))
    assert malicious["success"] is True
    assert malicious["prediction"] == "Phishing"
    assert malicious["shap_headline"] == "SHAP - Why was this URL flagged?"
    assert malicious["shap_explanation"]["top_features"]
    assert malicious["shap_summary"]
    assert malicious["risk_assessment"]["prediction"] == "Phishing"
    assert malicious["risk_assessment"]["risk_level"] == "HIGH"
    assert malicious["risk_assessment"]["reasons"]
    assert malicious["risk_assessment"]["recommendation"]


def test_upi_risk_shap_values_explain_capped_score():
    valid_payment = analyze_content(
        "upi://pay?pa=merchant%40okaxis&pn=Merchant&am=10&cu=INR&tn=Thanks"
    )
    valid_risk = assess_upi_risk(valid_payment)
    assert valid_risk["risk_score"] == 0
    assert valid_risk["shap_explanation"]["baseline"] == 0
    assert valid_risk["shap_explanation"]["top_features"] == []
    assert sum(
        item["shap_value"]
        for item in valid_risk["shap_explanation"]["all_features"]
    ) == pytest.approx(valid_risk["risk_score"])

    risky_payment = analyze_content(
        "upi://pay?pn=&am=0&cu=USD&tn=Urgent%20reward"
    )
    risky_risk = assess_upi_risk(risky_payment)
    shap_result = risky_risk["shap_explanation"]
    assert risky_risk["risk_score"] == 100
    assert shap_result["error"] is None
    assert sum(
        item["shap_value"] for item in shap_result["all_features"]
    ) == pytest.approx(100)
    assert sum(
        item["shap_value"] for item in shap_result["top_features"]
    ) == pytest.approx(risky_risk["risk_score"])
    assert any(item["feature"] == "upi_id_missing" for item in shap_result["all_features"])


def test_upi_qr_pipeline_returns_shap_explanation(monkeypatch, capsys):
    monkeypatch.setattr(
        qr_pipeline,
        "decode_qr",
        lambda _image_path: (
            "upi://pay?pa=merchant%40okaxis&pn=Merchant&am=10&cu=INR"
        ),
    )

    result = analyze_qr_image("unused.png")

    assert result["success"] is True
    assert result["qr_type"] == "upi_payment"
    assert result["shap_headline"].startswith("SHAP -")
    assert result["shap_explanation"]["top_features"] == []
    assert result["shap_summary"]
    assert result["risk_assessment"]["shap_explanation"] == result["shap_explanation"]
    report = capsys.readouterr().out
    assert "SHAP baseline:" in report
    assert "No UPI risk features contributed" in report
