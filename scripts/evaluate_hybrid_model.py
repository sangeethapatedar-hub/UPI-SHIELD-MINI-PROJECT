
import os
import sys
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from urllib.parse import urlparse
from catboost import CatBoostClassifier

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backend.qr_analysis.url_features import extract_url_features

DATASET_PATH = os.path.join(ROOT, "datasets", "urls", "phiusiil.csv")

CATBOOST_PATH = os.path.join(
    ROOT, "models", "url_catboost_domain_split.cbm"
)

MODEL_DIR = os.path.join(ROOT, "models")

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


def report_results(name, actual, predictions):

    print("\n==========", name, "==========")

    print(
        "Accuracy:",
        round(accuracy_score(actual, predictions) * 100, 2),
        "%"
    )

    print("\nClassification Report:")

    print(classification_report(
        actual,
        predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predictions, labels=[0, 1]))


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label"]).copy()

    df["group_domain"] = df["URL"].apply(get_domain)
    df = df.dropna(subset=["group_domain"]).copy()

    print("Records:", len(df))
    print("Unique domains:", df["group_domain"].nunique())

    print("\nExtracting URL features...")

    X = pd.DataFrame([
        extract_url_features(url)
        for url in df["URL"].astype(str)
    ])

    y = df["label"].astype(int)
    groups = df["group_domain"]

    # Reproduce the exact domain-separated split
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

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]

    # Check domain separation
    train_domains = set(groups.iloc[train_idx])
    val_domains = set(groups.iloc[val_idx])
    test_domains = set(groups.iloc[test_idx])

    assert train_domains.isdisjoint(val_domains)
    assert train_domains.isdisjoint(test_domains)
    assert val_domains.isdisjoint(test_domains)

    print("\nDomain separation: PASSED")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    # Load CatBoost model trained on this same split
    print("\nLoading CatBoost model...")

    catboost = CatBoostClassifier()
    catboost.load_model(CATBOOST_PATH)

    # Train Autoencoder only on legitimate training domains
    print("\nPreparing Autoencoder...")

    legitimate_train = X_train[y_train == 1]
    legitimate_val = X_val[y_val == 1]

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(legitimate_train)

    train_tensor = torch.tensor(
        train_scaled,
        dtype=torch.float32
    )

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_tensor),
        batch_size=512,
        shuffle=True
    )

    autoencoder = URLAutoencoder(
        input_size=X.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        autoencoder.parameters(),
        lr=0.001
    )

    criterion = nn.MSELoss()

    val_scaled = scaler.transform(legitimate_val)

    val_tensor = torch.tensor(
        val_scaled,
        dtype=torch.float32
    ).to(DEVICE)

    best_loss = float("inf")
    best_state = None
    patience = 6
    waiting = 0

    print("\nTraining Autoencoder...")

    for epoch in range(40):

        autoencoder.train()
        train_losses = []

        for (batch,) in loader:

            batch = batch.to(DEVICE)

            optimizer.zero_grad()

            reconstructed = autoencoder(batch)

            loss = criterion(reconstructed, batch)

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        autoencoder.eval()

        with torch.no_grad():
            val_reconstructed = autoencoder(val_tensor)

            val_loss = criterion(
                val_reconstructed,
                val_tensor
            ).item()

        print(
            f"Epoch {epoch + 1}/40 | "
            f"Train: {np.mean(train_losses):.6f} | "
            f"Validation: {val_loss:.6f}"
        )

        if val_loss < best_loss:

            best_loss = val_loss
            waiting = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in autoencoder.state_dict().items()
            }

        else:
            waiting += 1

        if waiting >= patience:
            print("Early stopping.")
            break

    autoencoder.load_state_dict(best_state)

    # Calibrate anomaly threshold on legitimate validation domains
    print("\nCalibrating anomaly threshold...")

    val_errors = calculate_errors(
        autoencoder,
        scaler,
        legitimate_val
    )

    threshold = float(np.quantile(val_errors, 0.99))

    print("Validation anomaly threshold:", threshold)

    # Evaluate on unseen test domains
    print("\nEvaluating test domains...")

    cat_predictions = catboost.predict(
        X_test
    ).astype(int).ravel()

    cat_probabilities = catboost.predict_proba(X_test)

    phishing_index = list(catboost.classes_).index(0)

    cat_phishing_probability = cat_probabilities[:, phishing_index]

    test_errors = calculate_errors(
        autoencoder,
        scaler,
        X_test
    )

    ae_predictions = (test_errors > threshold).astype(int)

    # Label convention: 0 = phishing, 1 = legitimate
    # Hybrid rule: flag if CatBoost OR Autoencoder detects phishing
    hybrid_predictions = np.where(
        (cat_predictions == 0) | (ae_predictions == 1),
        0,
        1
    )

    actual = y_test.to_numpy()

    report_results(
        "CATBOOST ONLY",
        actual,
        cat_predictions
    )

    report_results(
        "AUTOENCODER ONLY",
        (actual == 0).astype(int),
        ae_predictions
    )

    # Convert Autoencoder's anomaly decision into the project's labels
    report_results(
        "HYBRID CATBOOST + AUTOENCODER",
        actual,
        hybrid_predictions
    )

    cat_auc = roc_auc_score(
        (actual == 0).astype(int),
        cat_phishing_probability
    )

    ae_auc = roc_auc_score(
        (actual == 0).astype(int),
        test_errors
    )

    print("\n========== ROC-AUC COMPARISON ==========")
    print("CatBoost:", round(cat_auc, 4))
    print("Autoencoder:", round(ae_auc, 4))

    # Save separate hybrid-evaluation artifacts
    os.makedirs(MODEL_DIR, exist_ok=True)

    torch.save(
        {
            "model_state_dict": autoencoder.state_dict(),
            "input_size": X.shape[1],
            "feature_names": list(X.columns),
            "threshold": threshold
        },
        os.path.join(
            MODEL_DIR,
            "url_autoencoder_domain_split.pth"
        )
    )

    joblib.dump(
        scaler,
        os.path.join(
            MODEL_DIR,
            "url_autoencoder_domain_split_scaler.pkl"
        )
    )

    print("\nDomain-separated Autoencoder saved.")
    print("Hybrid evaluation completed.")


if __name__ == "__main__":
    main()
