from fastapi.testclient import TestClient

from backend import main


client = TestClient(main.app)


def test_analyze_message_returns_existing_model_output(monkeypatch):
    expected = {
        "module": "message_detection",
        "prediction": "Scam",
        "scam_probability": 0.9876,
        "ham_probability": 0.0124,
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
