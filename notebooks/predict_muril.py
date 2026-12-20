import torch
import json
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer


# ==========================================
# 1. LOAD TRAINED MURIL MODEL
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "multilingual_scam_model"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nLoading UPIShield MuRIL model...")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(device)
model.eval()

with open(MODEL_PATH / "label_mapping.json", "r") as f:
    label_mapping = json.load(f)

id_to_label = {
    int(value): key
    for key, value in label_mapping.items()
}

class_names = [
    id_to_label[i]
    for i in sorted(id_to_label.keys())
]

print("MuRIL model loaded successfully!")
print("Device:", device)


# ==========================================
# 2. GET PREDICTION PROBABILITIES
# ==========================================

def predict_probabilities(messages):

    inputs = tokenizer(
        messages,
        return_tensors="pt",
        padding=True,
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
    )

    return probabilities.cpu().numpy()


# ==========================================
# 3. PREDICT MESSAGE
# ==========================================

def predict_message(message):

    probabilities = predict_probabilities([message])[0]

    predicted_id = int(probabilities.argmax())

    predicted_label = id_to_label[predicted_id]

    confidence = float(probabilities[predicted_id]) * 100

    return {
        "prediction": predicted_label,
        "confidence": round(confidence, 2),
        "probabilities": probabilities
    }


# ==========================================
# 4. LIME EXPLAINABILITY
# ==========================================

explainer = LimeTextExplainer(
    class_names=class_names
)


def explain_message(message, predicted_id):

    explanation = explainer.explain_instance(
        message,
        predict_probabilities,
        labels=[predicted_id],
        num_features=8,
        num_samples=300
    )

    important_words = explanation.as_list(
        label=predicted_id
    )

    return important_words


# ==========================================
# 5. GENERATE HUMAN-READABLE EXPLANATION
# ==========================================

def generate_explanation(label, important_words):

    supporting_words = [
        word for word, weight in important_words
        if weight > 0
    ]

    opposing_words = [
        word for word, weight in important_words
        if weight < 0
    ]

    if supporting_words:

        evidence = ", ".join(supporting_words[:5])

        reason = (
            f"The following words or phrases influenced "
            f"the model towards the {label} classification: "
            f"{evidence}."
        )

    else:

        reason = (
            "No strongly positive word contributions "
            "were identified by LIME."
        )

    if opposing_words:

        reason += (
            "\nOther words contributed against this "
            "classification: "
            + ", ".join(opposing_words[:3]) + "."
        )

    return reason


# ==========================================
# 6. SAFETY RECOMMENDATIONS
# ==========================================

def safety_recommendation(label):

    if label.upper() == "SCAM":

        return [
            "Do not click suspicious links.",
            "Never share your UPI PIN or OTP.",
            "Verify the message through official bank channels.",
            "Do not scan unknown payment QR codes.",
            "Report suspected financial fraud through official channels."
        ]

    else:

        return [
            "No obvious scam pattern was detected.",
            "Still verify unexpected payment requests.",
            "Never share your UPI PIN or OTP.",
            "Check payment details before approving transactions."
        ]


# ==========================================
# 7. INTERACTIVE USER INPUT
# ==========================================

if __name__ == "__main__":

    print("\n====================================")
    print("       UPISHIELD - MURIL")
    print("  Multilingual Scam Detection")
    print("====================================")

    while True:

        message = input(
            "\nEnter message (type exit to quit): "
        ).strip()

        if message.lower() == "exit":

            print("\nThank you for using UPIShield!")
            break

        if not message:

            print("Please enter a valid message.")
            continue

        # Prediction
        result = predict_message(message)

        label = result["prediction"]
        confidence = result["confidence"]

        print("\n========== DETECTION RESULT ==========")

        print("Message:", message)

        print("Prediction:", label)

        print("Confidence:", confidence, "%")

        # LIME explanation
        print("\n========== LIME EXPLANATION ==========")

        explanation = explain_message(
            message,
            int(result["probabilities"].argmax())
        )

        for word, weight in explanation:

            direction = (
                "Supports prediction"
                if weight > 0
                else "Opposes prediction"
            )

            print(
                f"{word}: {weight:.4f} ({direction})"
            )

        # Human-readable explanation
        print("\n========== WHY THIS RESULT? ==========")

        reason = generate_explanation(
            label,
            explanation
        )

        print(reason)

        # Safety advice
        print("\n========== SAFETY RECOMMENDATIONS ==========")

        for advice in safety_recommendation(label):

            print("*", advice)

        print("\n====================================")