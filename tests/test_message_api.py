from fastapi.testclient import TestClient

from backend import main
from backend.message_detection import risk_level_from_scam_probability


client = TestClient(main.app)


def test_analyze_message_returns_existing_model_output(monkeypatch):
    expected = {
        "module": "message_detection",
        "prediction": "Scam",
        "scam_probability": 0.9876,
        "ham_probability": 0.0124,
        "risk_level": "HIGH",
        "indicators": [],
    }
    received = {}

    def detect_message(message):
        received["message"] = message
        return expected

    monkeypatch.setattr(main, "_detect_message", detect_message)

    response = client.post(
        "/analyze-message",
        json={"message": "Your account is blocked"},
    )

    assert response.status_code == 200
    assert response.json() == expected
    assert received["message"] == "Your account is blocked"


def test_analyze_message_rejects_empty_input_without_loading_model():
    response = client.post("/analyze-message", json={"message": "  "})

    assert response.status_code == 400
    assert response.json() == {"detail": "Message is required"}


def test_analyze_message_reports_missing_trained_model(monkeypatch):
    def missing_model(_message):
        raise FileNotFoundError("model not installed")

    monkeypatch.setattr(main, "_detect_message", missing_model)

    response = client.post(
        "/analyze-message",
        json={"message": "Please verify your account"},
    )

    assert response.status_code == 503
    assert "trained multilingual message model is not installed" in response.json()["detail"]


def test_message_risk_levels_use_probability_bands():
    assert risk_level_from_scam_probability(0.2999) == "LOW"
    assert risk_level_from_scam_probability(0.3) == "MEDIUM"
    assert risk_level_from_scam_probability(0.6999) == "MEDIUM"
    assert risk_level_from_scam_probability(0.7) == "HIGH"


def test_explain_message_returns_lime_output_on_demand(monkeypatch):
    expected = {
        "module": "message_detection",
        "prediction": "Scam",
        "scam_probability": 0.9876,
        "ham_probability": 0.0124,
        "risk_level": "HIGH",
        "indicators": [],
        "lime_explanation": {
            "label": "Scam",
            "features": [
                {
                    "word": "verify",
                    "weight": 0.24,
                    "effect": "supports_prediction",
                }
            ],
        },
    }
    received = {}

    def explain_message(message):
        received["message"] = message
        return expected

    monkeypatch.setattr(main, "_explain_message", explain_message)

    response = client.post(
        "/explain-message",
        json={"message": "Verify your account now"},
    )

    assert response.status_code == 200
    assert response.json() == expected
    assert received["message"] == "Verify your account now"


def test_explain_message_rejects_empty_input_without_loading_model():
    response = client.post("/explain-message", json={"message": "  "})

    assert response.status_code == 400
    assert response.json() == {"detail": "Message is required"}
