
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

MODEL_PATH = "models/multilingual_scam_model"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()


def detect_scam(message):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Enter a valid message.")

    inputs = tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    predicted_class = probabilities.argmax().item()

    prediction = model.config.id2label[predicted_class]

    confidence = probabilities[predicted_class].item() * 100

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2)
    }
