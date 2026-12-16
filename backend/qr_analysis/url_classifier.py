import json
from pathlib import Path

import joblib
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier

from backend.qr_analysis.url_features_v2 import (
    FEATURE_NAMES,
    extract_url_features,
)
from backend.urlnet.predict import (
    DEFAULT_MODEL_PATH as URLNET_MODEL_PATH,
    DEFAULT_PREPROCESSOR_PATH as URLNET_PREPROCESSOR_PATH,
    URLNetPredictor,
)


ROOT = Path(__file__).resolve().parents[2]

CATBOOST_PATH = ROOT / "models" / "url_catboost_v2.cbm"
AE_PATH = ROOT / "models" / "url_autoencoder_v2.pth"
SCALER_PATH = ROOT / "models" / "url_autoencoder_v2_scaler.pkl"
THRESHOLD_PATH = ROOT / "models" / "hybrid_thresholds_v2.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class URLAutoencoder(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )

        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_size),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class HybridURLClassifier:

    def __init__(self):
        required_files = [
            CATBOOST_PATH,
            AE_PATH,
            SCALER_PATH,
            THRESHOLD_PATH,
            URLNET_MODEL_PATH,
            URLNET_PREPROCESSOR_PATH,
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
            weights_only=True,
        )

        self.autoencoder = URLAutoencoder(
            checkpoint["input_size"]
        ).to(DEVICE)
        self.autoencoder.load_state_dict(checkpoint["model_state_dict"])
        self.autoencoder.eval()

        self.scaler = joblib.load(SCALER_PATH)
        self.urlnet = URLNetPredictor(
            model_path=URLNET_MODEL_PATH,
            preprocessor_path=URLNET_PREPROCESSOR_PATH,
        )

        with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
            thresholds = json.load(file)

        self.cat_threshold = float(
            thresholds.get("catboost_phishing_threshold", 0.50)
        )
        self.urlnet_threshold = float(
            thresholds.get("urlnet_phishing_threshold", 0.50)
        )
        self.ensemble_threshold = float(
            thresholds.get("ensemble_phishing_threshold", 0.50)
        )
        self.ae_threshold = float(
            thresholds["autoencoder_anomaly_threshold"]
        )

        self.phishing_index = list(self.catboost.classes_).index(0)

    def predict(self, url):
        urlnet_probability = self.urlnet.predict_proba(url)
        urlnet_flag = urlnet_probability >= self.urlnet_threshold

        try:
            features = extract_url_features(url)
        except ValueError as error:
            # Malformed hostnames (e.g., underscores in phishing hostnames)
            # cannot be scored by strict IDNA structural features; rely on
            # URLNet and treat the malformed hostname as an anomaly signal.
            is_phishing = urlnet_probability >= self.ensemble_threshold
            return {
                "url": url,
                "classification": "PHISHING" if is_phishing else "LEGITIMATE",
                "phishing_probability": round(urlnet_probability * 100, 2),
                "catboost_probability": None,
                "urlnet_probability": round(urlnet_probability * 100, 2),
                "reconstruction_error": None,
                "catboost_flag": False,
                "urlnet_flag": bool(urlnet_flag),
                "autoencoder_flag": True,
                "malformed_hostname_error": str(error),
                "detection_reason": (
                    "URLNet flagged the URL with a malformed hostname"
                    if urlnet_flag
                    else "Malformed URL hostname detected"
                ),
            }

        X = pd.DataFrame([features], columns=list(FEATURE_NAMES))

        probabilities = self.catboost.predict_proba(X)
        catboost_probability = float(probabilities[0][self.phishing_index])
        catboost_flag = catboost_probability >= self.cat_threshold

        scaled = self.scaler.transform(X)
        tensor = torch.tensor(scaled, dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            reconstructed = self.autoencoder(tensor)
            reconstruction_error = float(
                torch.mean((reconstructed - tensor) ** 2, dim=1).item()
            )

        autoencoder_flag = reconstruction_error >= self.ae_threshold

        ensemble_probability = 0.5 * catboost_probability + 0.5 * urlnet_probability
        is_phishing = (
            ensemble_probability >= self.ensemble_threshold
            or (catboost_flag and autoencoder_flag)
            or (urlnet_flag and autoencoder_flag)
        )

        flagged_models = []
        if catboost_flag:
            flagged_models.append("CatBoost")
        if urlnet_flag:
            flagged_models.append("URLNet")
        if autoencoder_flag:
            flagged_models.append("Autoencoder")

        if not flagged_models:
            detection_reason = "No model flagged the URL"
        elif len(flagged_models) == 3:
            detection_reason = "All models flagged the URL"
        else:
            detection_reason = " and ".join(flagged_models) + " flagged the URL"

        return {
            "url": url,
            "classification": "PHISHING" if is_phishing else "LEGITIMATE",
            "phishing_probability": round(ensemble_probability * 100, 2),
            "catboost_probability": round(catboost_probability * 100, 2),
            "urlnet_probability": round(urlnet_probability * 100, 2),
            "reconstruction_error": reconstruction_error,
            "catboost_flag": bool(catboost_flag),
            "urlnet_flag": bool(urlnet_flag),
            "autoencoder_flag": bool(autoencoder_flag),
            "detection_reason": detection_reason,
        }


if __name__ == "__main__":
    from backend.qr_analysis.risk_analyser import assess_url_risk

    classifier = HybridURLClassifier()
    test_url = input("Enter URL to analyze: ").strip()
    result = classifier.predict(test_url)
    risk = assess_url_risk(result)
    risk["prediction"] = result["classification"].title()

    print("\n========== HYBRID URL ANALYSIS ==========")
    for key, value in result.items():
        print(f"{key}: {value}")
    print("\n========== RISK ANALYSIS ==========")
    for key, value in risk.items():
        print(f"{key}: {value}")
    print("=========================================")
