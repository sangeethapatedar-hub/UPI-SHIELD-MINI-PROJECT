"""Train de-biased CatBoost v2 and URLAutoencoder v2 on URL dataset v2 features."""

import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.qr_analysis.url_features_v2 import (
    FEATURE_NAMES,
    extract_url_features,
)


TRAIN_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_train.csv"
TEST_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_test.csv"
MODEL_DIR = ROOT / "models"

CATBOOST_PATH = MODEL_DIR / "url_catboost_v2.cbm"
CATBOOST_METADATA_PATH = MODEL_DIR / "url_catboost_v2_features.json"
AE_PATH = MODEL_DIR / "url_autoencoder_v2.pth"
SCALER_PATH = MODEL_DIR / "url_autoencoder_v2_scaler.pkl"
THRESHOLDS_PATH = MODEL_DIR / "hybrid_thresholds_v2.json"

RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class URLAutoencoder(nn.Module):
    def __init__(self, input_size: int):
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


def _domain_groups(frame: pd.DataFrame) -> pd.Series:
    groups = []
    for url, domain in zip(frame["url"], frame["registrable_domain"]):
        dom = str(domain).strip().lower()
        if dom:
            groups.append(f"domain:{dom}")
        else:
            host = (urlsplit(str(url)).hostname or "").lower().rstrip(".")
            groups.append(f"host:{host or url}")
    return pd.Series(groups, index=frame.index)


def _featurize(urls: list[str]) -> tuple[pd.DataFrame, list[int]]:
    rows = []
    valid_indices = []
    for idx, url in enumerate(urls):
        try:
            rows.append(extract_url_features(url))
            valid_indices.append(idx)
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=list(FEATURE_NAMES)), valid_indices


def _evaluate_binary(actual_phishing: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        actual_phishing, predicted, labels=[0, 1]
    ).ravel()
    return {
        "accuracy": float(accuracy_score(actual_phishing, predicted)),
        "phishing_precision": float(
            precision_score(actual_phishing, predicted, zero_division=0)
        ),
        "phishing_recall": float(
            recall_score(actual_phishing, predicted, zero_division=0)
        ),
        "phishing_f1": float(
            f1_score(actual_phishing, predicted, zero_division=0)
        ),
        "phishing_roc_auc": float(roc_auc_score(actual_phishing, scores)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "confusion_matrix_legit_phish": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def main():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("Device:", DEVICE)
    df_train = pd.read_csv(TRAIN_DATASET_PATH, dtype=str, keep_default_na=False)
    df_test = pd.read_csv(TEST_DATASET_PATH, dtype=str, keep_default_na=False)
    df_train["label"] = df_train["label"].astype(int)
    df_test["label"] = df_test["label"].astype(int)

    # De-bias PhiUSIIL legitimate URLs: PhiUSIIL artificially prefixed 100% of
    # legitimate homepages with "www.". Stripping "www." on 60% removes that
    # structural shortcut while preserving the real domain.
    rng = np.random.default_rng(RANDOM_SEED)
    phi_legit = (df_train["source"] == "phiusiil_clean") & (df_train["label"] == 1)
    strip_mask = phi_legit & (rng.random(len(df_train)) < 0.60)
    df_train.loc[strip_mask, "url"] = df_train.loc[
        strip_mask, "url"
    ].str.replace("https://www.", "https://", n=1, regex=False)

    # Balance source influence so PhreshPhish's diverse path/query/subdomain
    # URLs are weighted comparably to PhiUSIIL homepages.
    weights = np.ones(len(df_train), dtype=float)
    is_phresh = df_train["source"].str.contains("phreshphish_train")
    weights[(~is_phresh) & (df_train["label"] == 0)] = 0.25
    weights[(~is_phresh) & (df_train["label"] == 1)] = 0.20
    weights[is_phresh & (df_train["label"] == 0)] = 3.0
    weights[is_phresh & (df_train["label"] == 1)] = 4.0

    print("Extracting v2 features for training set...")
    X_all, valid_tr = _featurize(df_train["url"].tolist())
    df_valid_tr = df_train.iloc[valid_tr].reset_index(drop=True)
    y_all = df_valid_tr["label"].to_numpy()
    w_all = weights[valid_tr]
    groups_all = _domain_groups(df_valid_tr)

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.15, random_state=RANDOM_SEED
    )
    tr_idx, val_idx = next(splitter.split(X_all, y_all, groups_all))
    assert set(groups_all.iloc[tr_idx]).isdisjoint(set(groups_all.iloc[val_idx]))

    print(
        f"Train rows: {len(tr_idx)}, Val rows: {len(val_idx)} "
        f"(0 overlapping domains)"
    )

    # 1. Train CatBoost v2
    cb_params = {
        "iterations": 1000,
        "depth": 8,
        "learning_rate": 0.05,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "auto_class_weights": "Balanced",
        "random_seed": RANDOM_SEED,
        "verbose": 100,
        "allow_writing_files": False,
        "thread_count": -1,
    }
    cb_model = CatBoostClassifier(**cb_params)
    cb_model.fit(
        X_all.iloc[tr_idx],
        y_all[tr_idx],
        sample_weight=w_all[tr_idx],
        eval_set=(X_all.iloc[val_idx], y_all[val_idx]),
        early_stopping_rounds=80,
        use_best_model=True,
    )

    phishing_index = list(cb_model.classes_).index(0)
    val_probs = cb_model.predict_proba(X_all.iloc[val_idx])[:, phishing_index]
    val_actual_phish = (y_all[val_idx] == 0).astype(int)
    val_cb_metrics = _evaluate_binary(val_actual_phish, val_probs, 0.50)
    print("CatBoost v2 validation metrics:", json.dumps(val_cb_metrics, indent=2))

    # 2. Train URLAutoencoder v2 on diverse legitimate URLs
    print("\nTraining URLAutoencoder v2 on diverse legitimate URLs...")
    phresh_leg = df_valid_tr[
        df_valid_tr["source"].str.contains("phreshphish_train")
        & (df_valid_tr["label"] == 1)
    ]
    phi_leg = df_valid_tr[
        (df_valid_tr["source"] == "phiusiil_clean")
        & (df_valid_tr["label"] == 1)
    ].sample(n=min(12000, int((df_valid_tr["source"] == "phiusiil_clean").sum())), random_state=RANDOM_SEED)

    leg_pool = pd.concat([phresh_leg, phresh_leg, phi_leg], ignore_index=True)
    leg_groups = _domain_groups(leg_pool)
    ae_split = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_SEED
    )
    ae_tr_i, ae_va_i = next(ae_split.split(leg_pool, leg_pool["label"], leg_groups))
    assert set(leg_groups.iloc[ae_tr_i]).isdisjoint(set(leg_groups.iloc[ae_va_i]))

    X_ae_tr, _ = _featurize(leg_pool.iloc[ae_tr_i]["url"].tolist())
    X_ae_va, _ = _featurize(leg_pool.iloc[ae_va_i]["url"].tolist())

    scaler = StandardScaler()
    tr_scaled = torch.tensor(scaler.fit_transform(X_ae_tr), dtype=torch.float32)
    va_scaled = torch.tensor(scaler.transform(X_ae_va), dtype=torch.float32).to(DEVICE)

    ae_model = URLAutoencoder(len(FEATURE_NAMES)).to(DEVICE)
    ae_opt = torch.optim.Adam(ae_model.parameters(), lr=1e-3)
    ae_crit = nn.MSELoss()
    ae_loader = DataLoader(TensorDataset(tr_scaled), batch_size=256, shuffle=True)

    best_ae_loss = float("inf")
    best_ae_state = None
    waiting = 0
    for epoch in range(40):
        ae_model.train()
        for (batch,) in ae_loader:
            batch = batch.to(DEVICE)
            ae_opt.zero_grad()
            loss = ae_crit(ae_model(batch), batch)
            loss.backward()
            ae_opt.step()

        ae_model.eval()
        with torch.no_grad():
            val_loss = ae_crit(ae_model(va_scaled), va_scaled).item()

        if val_loss < best_ae_loss:
            best_ae_loss = val_loss
            waiting = 0
            best_ae_state = {
                k: v.detach().cpu().clone() for k, v in ae_model.state_dict().items()
            }
        else:
            waiting += 1
            if waiting >= 6:
                break

    ae_model.load_state_dict(best_ae_state)
    ae_model.eval()
    with torch.no_grad():
        va_errors = torch.mean(
            (ae_model(va_scaled) - va_scaled) ** 2, dim=1
        ).cpu().numpy()

    # Use 99th percentile on diverse legitimate validation set (min floor 0.40)
    ae_threshold = float(max(np.quantile(va_errors, 0.99), 0.40))
    print(f"Autoencoder best val loss: {best_ae_loss:.4f}, p99 threshold: {ae_threshold:.4f}")

    # 3. Evaluate once on untouched independent test set
    print("\nExtracting v2 features for independent test set...")
    X_test, valid_te = _featurize(df_test["url"].tolist())
    y_test = df_test["label"].iloc[valid_te].to_numpy()
    actual_te_phish = (y_test == 0).astype(int)

    te_cb_probs = cb_model.predict_proba(X_test)[:, phishing_index]
    te_cb_metrics = _evaluate_binary(actual_te_phish, te_cb_probs, 0.50)

    te_scaled = torch.tensor(scaler.transform(X_test), dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        te_ae_errors = torch.mean(
            (ae_model(te_scaled) - te_scaled) ** 2, dim=1
        ).cpu().numpy()

    te_hybrid_pred = (
        (te_cb_probs >= 0.50) | (te_ae_errors >= ae_threshold)
    ).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        actual_te_phish, te_hybrid_pred, labels=[0, 1]
    ).ravel()
    te_hybrid_metrics = {
        "accuracy": float(accuracy_score(actual_te_phish, te_hybrid_pred)),
        "phishing_precision": float(
            precision_score(actual_te_phish, te_hybrid_pred, zero_division=0)
        ),
        "phishing_recall": float(
            recall_score(actual_te_phish, te_hybrid_pred, zero_division=0)
        ),
        "phishing_f1": float(
            f1_score(actual_te_phish, te_hybrid_pred, zero_division=0)
        ),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "confusion_matrix_legit_phish": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }

    print("Independent test CatBoost v2:", json.dumps(te_cb_metrics, indent=2))
    print("Independent test Hybrid (CB+AE) v2:", json.dumps(te_hybrid_metrics, indent=2))

    # 4. Save artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cb_model.save_model(str(CATBOOST_PATH))
    CATBOOST_METADATA_PATH.write_text(
        json.dumps(
            {
                "model_file": CATBOOST_PATH.name,
                "feature_count": len(FEATURE_NAMES),
                "feature_names": list(FEATURE_NAMES),
                "label_mapping": {"0": "Phishing", "1": "Legitimate"},
                "validation_metrics": val_cb_metrics,
                "independent_test_metrics": te_cb_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    torch.save(
        {
            "model_state_dict": best_ae_state,
            "input_size": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "threshold": ae_threshold,
        },
        AE_PATH,
    )
    joblib.dump(scaler, SCALER_PATH)

    THRESHOLDS_PATH.write_text(
        json.dumps(
            {
                "catboost_phishing_threshold": 0.50,
                "urlnet_phishing_threshold": 0.50,
                "ensemble_phishing_threshold": 0.50,
                "autoencoder_anomaly_threshold": ae_threshold,
                "catboost_test_metrics": te_cb_metrics,
                "hybrid_cb_ae_test_metrics": te_hybrid_metrics,
            },
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\nSaved v2 models and thresholds successfully.")


if __name__ == "__main__":
    main()
