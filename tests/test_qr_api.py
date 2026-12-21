from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.qr_analysis import qr_api


ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


@pytest.mark.parametrize(
    ("image_path", "expected_url"),
    [
        (
            ROOT
            / "datasets"
            / "QR Images"
            / "benign_qr_images_500"
            / "qr_0_benign_images.png",
            "https://data.worldbank.org/"
        ),
        (
            ROOT
            / "datasets"
            / "QR Images"
            / "malicious_qr_images_500"
            / "qr_0_malicious_images.png",
            "http://mobildeniz2025firsatlari.duckdns.org/"
        )
    ]
)
def test_scan_qr_runs_complete_pipeline(
    image_path,
    expected_url,
    monkeypatch
):
    pipeline = Mock(wraps=qr_api.analyze_qr_image)
    monkeypatch.setattr(qr_api, "analyze_qr_image", pipeline)

    response = client.post(
        "/scan-qr",
        files={
            "file": (
                image_path.name,
                image_path.read_bytes(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert result["qr_type"] == "website_url"
    assert result["extracted_content"]["url"] == expected_url
    assert {
        "url_analysis",
        "threat_intelligence",
        "risk_assessment"
    }.issubset(result)
    assert pipeline.call_count == 1


def test_analyze_url_includes_catboost_shap_explanation():
    response = client.post(
        "/analyze-url",
        json={"url": "https://google.com"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert result["prediction"]["classification"] == "LEGITIMATE"
    assert set(result["prediction"]).issuperset({
        "catboost_probability",
        "urlnet_probability",
        "phishing_probability",
        "shap_explanation",
    })
    shap_result = result["prediction"]["shap_explanation"]
    assert shap_result["error"] is None
    assert len(shap_result["top_features"]) == 5
    assert result["shap_headline"] == (
        "SHAP - Why was this URL considered legitimate?"
    )


def test_analyze_url_rejects_input_without_a_web_url(monkeypatch):
    def unexpected_analysis(_url):
        raise AssertionError("Invalid URL input must not reach URL analysis.")

    monkeypatch.setattr(qr_api, "analyze_url_pipeline", unexpected_analysis)

    response = client.post(
        "/analyze-url",
        json={"url": "this is not a URL"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "No URL found."}


def test_analyze_arbitrary_real_world_url():
    response = client.post(
        "/analyze-url",
        json={"url": "https://www.microsoft.com/en-us/"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["prediction"]["classification"] in {
        "LEGITIMATE",
        "PHISHING",
    }
    assert result["prediction"]["shap_explanation"]["top_features"]
    assert result["shap_headline"].startswith("SHAP -")
    assert result["shap_summary"]


def test_scan_qr_rejects_invalid_image():
    response = client.post(
        "/scan-qr",
        files={"file": ("invalid.png", b"not an image", "image/png")}
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid image"}


def test_scan_qr_rejects_image_without_readable_qr():
    image_path = ROOT / "docs" / "catboost_feature_importance.png"

    response = client.post(
        "/scan-qr",
        files={
            "file": (
                image_path.name,
                image_path.read_bytes(),
                "image/png"
            )
        }
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "No QR found in the uploaded image."
    }
