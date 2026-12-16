
import os
import sys
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backend.qr_analysis.url_features import extract_url_features

DATASET_PATH = os.path.join(ROOT, "datasets", "urls", "phiusiil.csv")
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
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def main():

    print("Device:", DEVICE)
    print("Loading dataset...")

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label"])

    print("Extracting URL features...")

    X = pd.DataFrame([
        extract_url_features(url)
        for url in df["URL"].astype(str)
    ])

    y = df["label"].astype(int)

    # Train only on legitimate URLs
    legitimate_X = X[y == 1].copy()

    print("Legitimate URL records:", len(legitimate_X))
    print("Feature count:", legitimate_X.shape[1])

    # Split legitimate URLs into train, validation and calibration
    train_X, remaining_X = train_test_split(
        legitimate_X,
        test_size=0.30,
        random_state=42
    )

    val_X, calibration_X = train_test_split(
        remaining_X,
        test_size=0.50,
        random_state=42
    )

    # Fit scaler only on training data
    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train_X)
    val_scaled = scaler.transform(val_X)
    calibration_scaled = scaler.transform(calibration_X)

    train_tensor = torch.tensor(
        train_scaled,
        dtype=torch.float32
    )

    val_tensor = torch.tensor(
        val_scaled,
        dtype=torch.float32
    ).to(DEVICE)

    calibration_tensor = torch.tensor(
        calibration_scaled,
        dtype=torch.float32
    ).to(DEVICE)

    loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=512,
        shuffle=True
    )

    model = URLAutoencoder(
        input_size=X.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.MSELoss()

    epochs = 40
    best_val_loss = float("inf")
    patience = 6
    waiting = 0

    print("\nStarting Autoencoder training...")

    for epoch in range(epochs):

        model.train()
        train_losses = []

        for (batch,) in loader:

            batch = batch.to(DEVICE)

            optimizer.zero_grad()

            reconstructed = model(batch)

            loss = criterion(reconstructed, batch)

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        model.eval()

        with torch.no_grad():
            val_reconstructed = model(val_tensor)

            val_loss = criterion(
                val_reconstructed,
                val_tensor
            ).item()

        train_loss = np.mean(train_losses)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Validation Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            waiting = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        else:
            waiting += 1

        if waiting >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)
    model.eval()

    # Calibrate anomaly threshold using legitimate calibration data
    with torch.no_grad():
        reconstructed = model(calibration_tensor)

        errors = torch.mean(
            (reconstructed - calibration_tensor) ** 2,
            dim=1
        ).cpu().numpy()

    threshold = float(np.quantile(errors, 0.99))

    os.makedirs(MODEL_DIR, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": X.shape[1],
            "feature_names": list(X.columns),
            "threshold": threshold
        },
        os.path.join(MODEL_DIR, "url_autoencoder.pth")
    )

    joblib.dump(
        scaler,
        os.path.join(MODEL_DIR, "url_autoencoder_scaler.pkl")
    )

    print("\n========== AUTOENCODER RESULTS ==========")
    print("Best validation loss:", best_val_loss)
    print("Anomaly threshold (99th percentile):", threshold)
    print("Device used:", DEVICE)
    print("Autoencoder saved successfully.")


if __name__ == "__main__":
    main()
