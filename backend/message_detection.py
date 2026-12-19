
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Locate the trained model inside the UPIShield project
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "multilingual_scam_model"

# IMPORTANT:
# These IDs must match the label mapping used when training your model.
HAM_LABEL_ID = 0
SCAM_LABEL_ID = 1

MAX_LENGTH = 128

# Select GPU if available; otherwise use CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load the model only when needed
_tokenizer = None
_model = None


def load_model():
    """Load the saved MuRIL model and tokenizer."""

    global _tokenizer, _model

    if _model is not None and _tokenizer is not None:
        return

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {MODEL_PATH}\n"
            "Train your model in Colab, download it, and place it "
            "inside models/multilingual_scam_model/."
        )

    _tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

    _model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    if _model.config.num_labels != 2:
        raise ValueError("Expected a binary Ham/Scam classification model.")

    _model.to(DEVICE)
    _model.eval()


def detect_message(message):
    """
    Classify a message as Scam or Ham.

    Returns the prediction and model probabilities.
    """

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please provide a non-empty message.")

    load_model()

    inputs = _tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = _model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    ham_probability = probabilities[HAM_LABEL_ID].item()
    scam_probability = probabilities[SCAM_LABEL_ID].item()

    prediction_id = int(torch.argmax(probabilities).item())

    prediction = (
        "Scam" if prediction_id == SCAM_LABEL_ID else "Ham"
    )

    return {
        "module": "message_detection",
        "prediction": prediction,
        "scam_probability": round(scam_probability, 4),
        "ham_probability": round(ham_probability, 4),
        "indicators": []
    }


if __name__ == "__main__":
    test_message = input("Enter a message to check: ")

    result = detect_message(test_message)

    print("\nUPIShield Message Detection Result")
    print("----------------------------------")
    print("Prediction:", result["prediction"])
    print("Scam probability:", result["scam_probability"])
    print("Ham probability:", result["ham_probability"])
