
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier

from backend.qr_analysis.url_features import extract_url_features


ROOT = Path(__file__).resolve().parents[2]

CATBOOST_PATH = ROOT / "models" / "url_catboost_domain_split.cbm"
AE_PATH = ROOT / "models" / "url_autoencoder_domain_split.pth"
SCALER_PATH = ROOT / "models" / "url_autoencoder_domain_split_scaler.pkl"
THRESHOLD_PATH = ROOT / "models" / "hybrid_thresholds.json"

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


class HybridURLClassifier:

    def __init__(self):

        required_files = [
            CATBOOST_PATH,
            AE_PATH,
            SCALER_PATH,
            THRESHOLD_PATH
        ]

        for path in required_files:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required model file not found: {path}"
                )

        self.catboost = CatBoostClassifier()
        self.catboost.load_model(str(CATBOOST_PATH))

        checkpoint = torch.load(
            AE_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        self.autoencoder = URLAutoencoder(
            checkpoint["input_size"]
        ).to(DEVICE)

        self.autoencoder.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.autoencoder.eval()

        self.scaler = joblib.load(SCALER_PATH)

        with open(THRESHOLD_PATH, "r") as file:
            thresholds = json.load(file)

        self.cat_threshold = thresholds[
            "catboost_phishing_threshold"
        ]

        self.ae_threshold = thresholds[
            "autoencoder_anomaly_threshold"
        ]

        self.phishing_index = list(
            self.catboost.classes_
        ).index(0)

    def predict(self, url):

        features = extract_url_features(url)

        X = pd.DataFrame([features])

        # CatBoost phishing probability
        probabilities = self.catboost.predict_proba(X)

        phishing_probability = float(
            probabilities[0][self.phishing_index]
        )

        catboost_flag = (
            phishing_probability >= self.cat_threshold
        )

        # Autoencoder reconstruction error
        scaled = self.scaler.transform(X)

        tensor = torch.tensor(
            scaled,
            dtype=torch.float32
        ).to(DEVICE)

        with torch.no_grad():

            reconstructed = self.autoencoder(tensor)

            reconstruction_error = float(
                torch.mean(
                    (reconstructed - tensor) ** 2,
                    dim=1
                ).item()
            )

        autoencoder_flag = (
            reconstruction_error >= self.ae_threshold
        )

        # Hybrid OR decision
        is_phishing = catboost_flag or autoencoder_flag

        return {
            "url": url,
            "classification": (
                "PHISHING" if is_phishing else "LEGITIMATE"
            ),
            "phishing_probability": round(
                phishing_probability * 100, 2
            ),
            "reconstruction_error": reconstruction_error,
            "catboost_flag": bool(catboost_flag),
            "autoencoder_flag": bool(autoencoder_flag),
            "detection_reason": (
                "Both models flagged the URL"
                if catboost_flag and autoencoder_flag
                else "CatBoost flagged the URL"
                if catboost_flag
                else "Autoencoder flagged the URL"
                if autoencoder_flag
                else "Neither model flagged the URL"
            )
        }


if __name__ == "__main__":

    classifier = HybridURLClassifier()

    test_url = input("Enter URL to analyze: ").strip()

    result = classifier.predict(test_url)

    print("\n========== HYBRID URL ANALYSIS ==========")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("=========================================")
