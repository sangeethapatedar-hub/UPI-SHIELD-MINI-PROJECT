
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from urllib.parse import urlparse
from catboost import CatBoostClassifier

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, ROOT)

from backend.qr_analysis.url_features import extract_url_features

DATASET_PATH = os.path.join(ROOT, "datasets", "urls", "phiusiil.csv")

CATBOOST_PATH = os.path.join(
    ROOT, "models", "url_catboost_domain_split.cbm"
)

AE_PATH = os.path.join(
    ROOT, "models", "url_autoencoder_domain_split.pth"
)

SCALER_PATH = os.path.join(
    ROOT, "models", "url_autoencoder_domain_split_scaler.pkl"
)

OUTPUT_PATH = os.path.join(
    ROOT, "models", "hybrid_thresholds.json"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_RECALL = 0.99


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


def get_domain(url):

    url = str(url).strip()

    if "://" not in url:
        url = "//" + url

    domain = urlparse(url).hostname

    if not domain:
        return None

    domain = domain.lower().strip(".")

    if domain.startswith("www."):
        domain = domain[4:]

    return domain


def calculate_errors(model, scaler, X):

    scaled = scaler.transform(X)

    tensor = torch.tensor(
        scaled,
        dtype=torch.float32
    ).to(DEVICE)

    errors = []

    model.eval()

    with torch.no_grad():

        for batch in tensor.split(4096):

            reconstructed = model(batch)

            batch_errors = torch.mean(
                (reconstructed - batch) ** 2,
                dim=1
            )

            errors.extend(batch_errors.cpu().numpy())

    return np.asarray(errors)


def get_metrics(actual, predicted):

    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(
            actual, predicted, zero_division=0
        )),
        "recall": float(recall_score(
            actual, predicted, zero_division=0
        )),
        "f1": float(f1_score(
            actual, predicted, zero_division=0
        ))
    }


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label"]).copy()

    df["group_domain"] = df["URL"].apply(get_domain)
    df = df.dropna(subset=["group_domain"]).copy()

    print("Extracting URL features...")

    X = pd.DataFrame([
        extract_url_features(url)
        for url in df["URL"].astype(str)
    ])

    y = df["label"].astype(int)
    groups = df["group_domain"]

    # Reproduce the same domain-separated split
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_pool_idx, test_idx = next(
        first_split.split(X, y, groups)
    )

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.1875,
        random_state=43
    )

    train_relative_idx, val_relative_idx = next(
        second_split.split(
            X.iloc[train_pool_idx],
            y.iloc[train_pool_idx],
            groups.iloc[train_pool_idx]
        )
    )

    train_idx = train_pool_idx[train_relative_idx]
    val_idx = train_pool_idx[val_relative_idx]

    X_val = X.iloc[val_idx]
    X_test = X.iloc[test_idx]

    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]

    # Confirm no domain overlap
    train_domains = set(groups.iloc[train_idx])
    val_domains = set(groups.iloc[val_idx])
    test_domains = set(groups.iloc[test_idx])

    assert train_domains.isdisjoint(val_domains)
    assert train_domains.isdisjoint(test_domains)
    assert val_domains.isdisjoint(test_domains)

    print("Domain separation: PASSED")
    print("Validation records:", len(X_val))
    print("Test records:", len(X_test))

    # Load CatBoost
    print("\nLoading CatBoost...")

    catboost = CatBoostClassifier()
    catboost.load_model(CATBOOST_PATH)

    # Load Autoencoder and scaler
    print("Loading Autoencoder...")

    checkpoint = torch.load(
        AE_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    scaler = joblib.load(SCALER_PATH)

    autoencoder = URLAutoencoder(
        checkpoint["input_size"]
    ).to(DEVICE)

    autoencoder.load_state_dict(
        checkpoint["model_state_dict"]
    )

    autoencoder.eval()

    # Obtain phishing probabilities
    val_probabilities = catboost.predict_proba(X_val)
    test_probabilities = catboost.predict_proba(X_test)

    phishing_index = list(catboost.classes_).index(0)

    val_cat_scores = val_probabilities[:, phishing_index]
    test_cat_scores = test_probabilities[:, phishing_index]

    # Obtain reconstruction errors
    print("\nCalculating reconstruction errors...")

    val_ae_scores = calculate_errors(
        autoencoder, scaler, X_val
    )

    test_ae_scores = calculate_errors(
        autoencoder, scaler, X_test
    )

    # Convert labels: 1 = phishing, 0 = legitimate
    val_actual = (y_val == 0).astype(int).to_numpy()
    test_actual = (y_test == 0).astype(int).to_numpy()

    # Existing Autoencoder calibration threshold
    old_ae_threshold = float(checkpoint["threshold"])

    # Candidate thresholds generated from validation data only
    quantiles = np.linspace(0.0, 1.0, 101)

    cat_candidates = np.unique(
        np.quantile(val_cat_scores, quantiles)
    )

    ae_candidates = np.unique(
        np.quantile(val_ae_scores, quantiles)
    )

    cat_candidates = np.append(cat_candidates, np.inf)
    ae_candidates = np.append(ae_candidates, np.inf)

    print("\nOptimizing hybrid thresholds...")
    print("Target phishing recall:", TARGET_RECALL)

    best = None

    # Phishing is flagged if either model crosses its threshold
    for cat_threshold in cat_candidates:

        cat_flags = val_cat_scores >= cat_threshold

        for ae_threshold in ae_candidates:

            ae_flags = val_ae_scores >= ae_threshold

            predicted = (
                cat_flags | ae_flags
            ).astype(int)

            metrics = get_metrics(
                val_actual,
                predicted
            )

            if metrics["recall"] < TARGET_RECALL:
                continue

            tn, fp, fn, tp = confusion_matrix(
                val_actual,
                predicted,
                labels=[0, 1]
            ).ravel()

            fpr = fp / (fp + tn) if (fp + tn) else 0

            # Minimize false positives, then maximize precision
            objective = (
                fpr,
                -metrics["precision"],
                -metrics["recall"]
            )

            if best is None or objective < best["objective"]:

                best = {
                    "objective": objective,
                    "cat_threshold": float(cat_threshold),
                    "ae_threshold": float(ae_threshold),
                    "metrics": metrics,
                    "fpr": float(fpr)
                }

    if best is None:
        raise RuntimeError(
            "No threshold combination achieved the target recall. "
            "We need to reconsider the target or model."
        )

    print("\n========== SELECTED THRESHOLDS ==========")

    print(
        "CatBoost phishing threshold:",
        best["cat_threshold"]
    )

    print(
        "Autoencoder anomaly threshold:",
        best["ae_threshold"]
    )

    print("\nValidation metrics:")
    print(best["metrics"])
    print("Validation false-positive rate:", best["fpr"])

    # Evaluate once on the untouched test domains
    test_predictions = (
        (test_cat_scores >= best["cat_threshold"]) |
        (test_ae_scores >= best["ae_threshold"])
    ).astype(int)

    print("\n========== FINAL TEST EVALUATION ==========")

    print(
        "Accuracy:",
        round(
            accuracy_score(test_actual, test_predictions) * 100,
            2
        ),
        "%"
    )

    print("\nClassification report:")
    print(classification_report(
        test_actual,
        test_predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(
        test_actual,
        test_predictions,
        labels=[0, 1]
    ))

    test_metrics = get_metrics(
        test_actual,
        test_predictions
    )

    print("\nTest metrics:", test_metrics)

    # Save selected thresholds and validation results
    output = {
        "decision_rule": (
            "Flag phishing if CatBoost phishing probability "
            "OR Autoencoder reconstruction error crosses "
            "its selected threshold."
        ),
        "target_phishing_recall": TARGET_RECALL,
        "catboost_phishing_threshold": best["cat_threshold"],
        "autoencoder_anomaly_threshold": best["ae_threshold"],
        "validation_metrics": best["metrics"],
        "validation_false_positive_rate": best["fpr"],
        "test_metrics": test_metrics,
        "test_confusion_matrix": confusion_matrix(
            test_actual,
            test_predictions,
            labels=[0, 1]
        ).tolist()
    }

    with open(OUTPUT_PATH, "w") as file:
        json.dump(output, file, indent=4)

    print("\nThreshold configuration saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
