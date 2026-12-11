
import os
import sys
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backend.qr_analysis.url_features import extract_url_features

DATASET_PATH = os.path.join(ROOT, "datasets", "urls", "phiusiil.csv")
MODEL_PATH = os.path.join(ROOT, "models", "url_autoencoder.pth")
SCALER_PATH = os.path.join(ROOT, "models", "url_autoencoder_scaler.pkl")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class URLAutoencoder(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )

        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_size)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main():

    print("Loading dataset and Autoencoder...")

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label"]).copy()

    X = pd.DataFrame([
        extract_url_features(url)
        for url in df["URL"].astype(str)
    ])

    y = df["label"].astype(int)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    scaler = joblib.load(SCALER_PATH)

    model = URLAutoencoder(checkpoint["input_size"]).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    X_scaled = scaler.transform(X)

    tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    ).to(DEVICE)

    print("Calculating reconstruction errors...")

    errors_list = []

    with torch.no_grad():
        for batch in tensor.split(4096):
            reconstructed = model(batch)

            errors = torch.mean(
                (reconstructed - batch) ** 2,
                dim=1
            )

            errors_list.extend(errors.cpu().numpy())

    errors = np.asarray(errors_list)

    threshold = checkpoint["threshold"]

    # Higher reconstruction error means anomalous
    anomaly_predictions = (errors > threshold).astype(int)

    # Here 1 means phishing/anomalous
    actual = (y == 0).astype(int)

    print("\n========== AUTOENCODER EVALUATION ==========")

    print("Threshold:", threshold)
    print("Anomalies detected:", anomaly_predictions.sum())

    print("\nClassification Report:")
    print(classification_report(
        actual,
        anomaly_predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(actual, anomaly_predictions, labels=[0, 1]))

    auc = roc_auc_score(actual, errors)

    print("\nAnomaly ROC-AUC:", round(auc, 4))
    print("Evaluation device:", DEVICE)


if __name__ == "__main__":
    main()
