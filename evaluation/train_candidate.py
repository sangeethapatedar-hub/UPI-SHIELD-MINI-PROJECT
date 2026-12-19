"""Train candidate URL models using training data only and a PhreshPhish holdout."""

import json
import sys
from pathlib import Path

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

from backend.qr_analysis.url_features_v2 import FEATURE_NAMES, extract_url_features
from backend.url_training import (
    domain_groups as _domain_groups,
    split_phreshphish_validation,
)
from backend.urlnet.dataset import URLDataset
from backend.urlnet.model import URLNet
from backend.urlnet.preprocessing import URLPreprocessor
from scripts.train_hybrid_v2 import URLAutoencoder


TRAIN_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_train.csv"
CANDIDATE_DIR = ROOT / "models" / "experiments" / "accuracy98_candidate"
VALIDATION_RESULTS_PATH = ROOT / "evaluation" / "accuracy98_candidate_validation.json"
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
URLNET_EPOCHS = 12
URLNET_PATIENCE = 3


def _feature_rows(urls: list[str]) -> tuple[pd.DataFrame, list[int]]:
    rows = []
    valid_indices = []
    for index, url in enumerate(urls):
        try:
            rows.append(extract_url_features(url))
            valid_indices.append(index)
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=list(FEATURE_NAMES)), valid_indices


def _validation_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    training_indices, validation_indices = split_phreshphish_validation(
        frame,
        random_state=2026,
    )
    return (
        frame.iloc[training_indices].reset_index(drop=True),
        frame.iloc[validation_indices].reset_index(drop=True),
    )


def _binary_metrics(
    actual: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    predictions: np.ndarray | None = None,
) -> dict:
    predicted = (
        (scores >= threshold).astype(int)
        if predictions is None
        else predictions.astype(int)
    )
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "n": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(actual, scores))
            if len(np.unique(actual)) == 2
            else None
        ),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
        "confusion_matrix_actual_legitimate_phishing": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
    }


def _catboost_sample_weights(frame: pd.DataFrame) -> np.ndarray:
    weights = np.ones(len(frame), dtype=float)
    is_phresh = frame["source"].str.contains("phreshphish_train", regex=False)
    weights[(~is_phresh) & (frame["label"] == 0)] = 0.25
    weights[(~is_phresh) & (frame["label"] == 1)] = 0.20
    weights[is_phresh & (frame["label"] == 0)] = 3.0
    weights[is_phresh & (frame["label"] == 1)] = 4.0
    return weights


def _train_catboost(
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[CatBoostClassifier, np.ndarray, np.ndarray, list[int]]:
    train_features, train_valid_indices = _feature_rows(training["url"].tolist())
    valid_features, valid_indices = _feature_rows(validation["url"].tolist())
    if not train_valid_indices or not valid_indices:
        raise ValueError("CatBoost requires feature-valid train and validation rows.")

    train_frame = training.iloc[train_valid_indices].reset_index(drop=True)
    valid_frame = validation.iloc[valid_indices].reset_index(drop=True)
    train_labels = train_frame["label"].to_numpy()
    valid_labels = (valid_frame["label"].to_numpy() == 0).astype(int)
    sample_weights = _catboost_sample_weights(train_frame)

    model = CatBoostClassifier(
        iterations=1000,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=RANDOM_SEED,
        verbose=100,
        allow_writing_files=False,
        thread_count=-1,
    )
    model.fit(
        train_features,
        train_labels,
        sample_weight=sample_weights,
        eval_set=(valid_features, valid_frame["label"].to_numpy()),
        early_stopping_rounds=80,
        use_best_model=True,
    )
    phishing_index = list(model.classes_).index(0)
    valid_scores = model.predict_proba(valid_features)[:, phishing_index]
    return model, valid_scores, valid_labels, valid_indices


def _urlnet_loader(urls: list[str], labels: np.ndarray, processor, shuffle: bool):
    chars, words = processor.transform(urls)
    dataset = URLDataset(chars, words, labels.tolist())
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )


def _predict_urlnet(model: URLNet, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities = []
    labels = []
    with torch.inference_mode():
        for chars, words, batch_labels in loader:
            logits = model(chars.to(DEVICE), words.to(DEVICE))
            probabilities.extend(
                torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
            )
            labels.extend(batch_labels.tolist())
    return np.asarray(probabilities), np.asarray(labels)


def _train_urlnet(
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[URLNet, URLPreprocessor, np.ndarray, np.ndarray]:
    phresh_training = training[
        training["source"].str.contains("phreshphish_train", regex=False)
    ].copy()
    phi_training = training[training["source"] == "phiusiil_clean"].copy()

    phi_phishing = phi_training[phi_training["label"] == 0].sample(
        n=min(14000, int((phi_training["label"] == 0).sum())),
        random_state=RANDOM_SEED,
    )
    phi_legitimate = phi_training[phi_training["label"] == 1].sample(
        n=min(20000, int((phi_training["label"] == 1).sum())),
        random_state=RANDOM_SEED,
    )
    training_pool = pd.concat(
        [phresh_training, phi_phishing, phi_legitimate],
        ignore_index=True,
    )

    processor = URLPreprocessor(
        max_char_length=200,
        max_word_length=50,
        max_word_vocab_size=50000,
        min_word_frequency=2,
    )
    processor.fit(training_pool["url"].tolist())

    train_targets = (training_pool["label"].to_numpy() == 0).astype(int)
    validation_targets = (validation["label"].to_numpy() == 0).astype(int)
    train_loader = _urlnet_loader(
        training_pool["url"].tolist(),
        train_targets,
        processor,
        shuffle=True,
    )
    validation_loader = _urlnet_loader(
        validation["url"].tolist(),
        validation_targets,
        processor,
        shuffle=False,
    )

    torch.manual_seed(RANDOM_SEED)
    model = URLNet(
        char_vocab_size=len(processor.char_vocab),
        word_vocab_size=len(processor.word_vocab),
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-5,
    )

    best_accuracy = -1.0
    best_auc = -1.0
    best_state = None
    waiting = 0
    best_probabilities = None
    for epoch in range(URLNET_EPOCHS):
        model.train()
        for chars, words, labels in train_loader:
            chars = chars.to(DEVICE)
            words = words.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(chars, words), labels)
            loss.backward()
            optimizer.step()

        validation_probabilities, observed_labels = _predict_urlnet(
            model,
            validation_loader,
        )
        validation_auc = float(
            roc_auc_score(observed_labels, validation_probabilities)
        )
        validation_accuracy = float(
            accuracy_score(observed_labels, validation_probabilities >= 0.50)
        )
        print(
            f"URLNet epoch {epoch + 1}/{URLNET_EPOCHS}: "
            f"PhreshPhish validation accuracy={validation_accuracy:.5f}, "
            f"ROC-AUC={validation_auc:.5f}"
        )
        validation_key = (validation_accuracy, validation_auc)
        best_key = (best_accuracy, best_auc)
        if validation_key > best_key:
            best_accuracy = validation_accuracy
            best_auc = validation_auc
            waiting = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_probabilities = validation_probabilities.copy()
        else:
            waiting += 1
            if waiting >= URLNET_PATIENCE:
                break

    if best_state is None or best_probabilities is None:
        raise RuntimeError("URLNet training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    return model, processor, best_probabilities, validation_targets


def _train_autoencoder(
    training: pd.DataFrame,
) -> tuple[URLAutoencoder, StandardScaler, float]:
    phresh_legitimate = training[
        training["source"].str.contains("phreshphish_train", regex=False)
        & (training["label"] == 1)
    ]
    phi_legitimate = training[
        (training["source"] == "phiusiil_clean")
        & (training["label"] == 1)
    ].sample(
        n=min(
            12000,
            int(
                (
                    (training["source"] == "phiusiil_clean")
                    & (training["label"] == 1)
                ).sum()
            ),
        ),
        random_state=RANDOM_SEED,
    )
    legitimate_pool = pd.concat(
        [phresh_legitimate, phi_legitimate],
        ignore_index=True,
    )
    if legitimate_pool.empty:
        raise ValueError("Autoencoder requires legitimate training URLs.")

    groups = _domain_groups(legitimate_pool)
    train_indices, validation_indices = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=RANDOM_SEED,
        ).split(
            legitimate_pool,
            legitimate_pool["label"],
            groups,
        )
    )
    train_features, train_valid_indices = _feature_rows(
        legitimate_pool.iloc[train_indices]["url"].tolist()
    )
    validation_features, validation_valid_indices = _feature_rows(
        legitimate_pool.iloc[validation_indices]["url"].tolist()
    )
    if not train_valid_indices or not validation_valid_indices:
        raise ValueError("Autoencoder split has no feature-valid URLs.")

    scaler = StandardScaler()
    train_scaled = torch.tensor(
        scaler.fit_transform(train_features),
        dtype=torch.float32,
    )
    validation_scaled = torch.tensor(
        scaler.transform(validation_features),
        dtype=torch.float32,
        device=DEVICE,
    )
    model = URLAutoencoder(len(FEATURE_NAMES)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(train_scaled),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )

    best_loss = float("inf")
    best_state = None
    waiting = 0
    for _ in range(40):
        model.train()
        for (batch,) in loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_loss = criterion(
                model(validation_scaled),
                validation_scaled,
            ).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            waiting = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            waiting += 1
            if waiting >= 6:
                break

    if best_state is None:
        raise RuntimeError("Autoencoder training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        validation_errors = torch.mean(
            (model(validation_scaled) - validation_scaled) ** 2,
            dim=1,
        ).cpu().numpy()
    threshold = float(max(np.quantile(validation_errors, 0.99), 0.40))
    return model, scaler, threshold


def _candidate_autoencoder_errors(
    model: URLAutoencoder,
    scaler: StandardScaler,
    features: pd.DataFrame,
) -> np.ndarray:
    scaled = scaler.transform(features)
    tensor = torch.tensor(scaled, dtype=torch.float32, device=DEVICE)
    with torch.inference_mode():
        return torch.mean((model(tensor) - tensor) ** 2, dim=1).cpu().numpy()


def _save_candidate_models(
    catboost: CatBoostClassifier,
    urlnet: URLNet,
    processor: URLPreprocessor,
    autoencoder: URLAutoencoder,
    scaler: StandardScaler,
    autoencoder_threshold: float,
) -> None:
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=False)
    catboost.save_model(str(CANDIDATE_DIR / "url_catboost.cbm"))
    torch.save(
        {
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in urlnet.state_dict().items()
            },
            "char_vocab_size": len(processor.char_vocab),
            "word_vocab_size": len(processor.word_vocab),
            "char_embedding_dim": 32,
            "word_embedding_dim": 64,
            "num_filters": 64,
            "num_classes": 2,
        },
        CANDIDATE_DIR / "urlnet_best.pth",
    )
    processor.save(str(CANDIDATE_DIR / "preprocessor.json"))
    torch.save(
        {
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in autoencoder.state_dict().items()
            },
            "input_size": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "threshold": autoencoder_threshold,
        },
        CANDIDATE_DIR / "url_autoencoder.pth",
    )
    joblib.dump(scaler, CANDIDATE_DIR / "url_autoencoder_scaler.pkl")
    (CANDIDATE_DIR / "thresholds.json").write_text(
        json.dumps(
            {
                "catboost_phishing_threshold": 0.50,
                "urlnet_phishing_threshold": 0.50,
                "ensemble_phishing_threshold": 0.50,
                "autoencoder_anomaly_threshold": autoencoder_threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    if CANDIDATE_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite candidate artifacts: {CANDIDATE_DIR}"
        )
    if VALIDATION_RESULTS_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite validation results: {VALIDATION_RESULTS_PATH}"
        )
    if not TRAIN_DATASET_PATH.is_file():
        raise FileNotFoundError(f"Training CSV not found: {TRAIN_DATASET_PATH}")

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    frame = pd.read_csv(
        TRAIN_DATASET_PATH,
        dtype=str,
        keep_default_na=False,
    )
    required_columns = {"url", "label", "source", "registrable_domain"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            "Training CSV is missing columns: "
            + ", ".join(sorted(missing_columns))
        )
    frame["label"] = frame["label"].astype(int)
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Training labels must use 0=Phishing and 1=Legitimate.")

    training, validation = _validation_split(frame)
    print(
        f"Training rows: {len(training)}; PhreshPhish validation rows: "
        f"{len(validation)}; validation groups are domain-disjoint."
    )
    print(
        "Validation source counts:",
        validation["source"].value_counts().to_dict(),
    )

    print("Training CatBoost candidate...")
    (
        catboost,
        catboost_valid_scores,
        catboost_valid_labels,
        catboost_valid_indices,
    ) = _train_catboost(training, validation)

    print("Training URLNet candidate...")
    urlnet, processor, urlnet_valid_scores, urlnet_valid_targets = _train_urlnet(
        training,
        validation,
    )
    if not np.array_equal(
        urlnet_valid_targets[catboost_valid_indices],
        catboost_valid_labels,
    ):
        raise RuntimeError("CatBoost and URLNet validation labels are misaligned.")

    print("Training autoencoder candidate using training rows only...")
    autoencoder, scaler, ae_threshold = _train_autoencoder(training)
    valid_features, valid_feature_indices = _feature_rows(
        validation["url"].tolist()
    )
    if valid_feature_indices != catboost_valid_indices:
        raise RuntimeError("Feature extraction is not deterministic across models.")
    feature_valid_mask = np.zeros(len(validation), dtype=bool)
    feature_valid_mask[valid_feature_indices] = True
    valid_labels = (validation["label"].to_numpy() == 0).astype(int)
    valid_features = valid_features.reset_index(drop=True)
    ae_valid_errors = _candidate_autoencoder_errors(
        autoencoder,
        scaler,
        valid_features,
    )

    if len(catboost_valid_scores) != len(valid_feature_indices):
        raise RuntimeError("CatBoost validation rows do not match feature rows.")
    catboost_scores = np.full(len(validation), np.nan, dtype=float)
    catboost_scores[feature_valid_mask] = catboost_valid_scores
    ae_errors = np.full(len(validation), np.nan, dtype=float)
    ae_errors[feature_valid_mask] = ae_valid_errors
    urlnet_scores = urlnet_valid_scores

    valid_catboost = catboost_scores[feature_valid_mask]
    valid_ae_errors = ae_errors[feature_valid_mask]
    valid_actual = valid_labels[feature_valid_mask]
    cat_threshold = 0.50
    urlnet_threshold = 0.50
    ensemble_threshold = 0.50
    ae_flags = valid_ae_errors >= ae_threshold
    cat_flags = valid_catboost >= cat_threshold
    urlnet_valid_flags = urlnet_scores[feature_valid_mask] >= urlnet_threshold

    hybrid_scores = 0.5 * catboost_scores + 0.5 * urlnet_scores
    hybrid_scores[~feature_valid_mask] = urlnet_scores[~feature_valid_mask]
    hybrid_without_ae = (
        hybrid_scores >= ensemble_threshold
    ).astype(int)
    hybrid_with_ae = hybrid_without_ae.copy()
    hybrid_with_ae[feature_valid_mask] = (
        hybrid_without_ae[feature_valid_mask].astype(bool)
        | (cat_flags & ae_flags)
        | (urlnet_valid_flags & ae_flags)
    ).astype(int)

    metrics = {
        "validation_scope": (
            "Domain-separated PhreshPhish training holdout only; no independent "
            "test data was read or used."
        ),
        "rows": {
            "training": int(len(training)),
            "validation": int(len(validation)),
            "validation_phishing": int(valid_labels.sum()),
            "validation_legitimate": int((valid_labels == 0).sum()),
            "feature_valid_validation": int(feature_valid_mask.sum()),
            "feature_invalid_validation": int((~feature_valid_mask).sum()),
        },
        "thresholds": {
            "catboost_phishing_threshold": cat_threshold,
            "urlnet_phishing_threshold": urlnet_threshold,
            "ensemble_phishing_threshold": ensemble_threshold,
            "autoencoder_anomaly_threshold": ae_threshold,
            "threshold_note": "Existing 0.50 model thresholds retained; AE threshold derived from an inner legitimate-only holdout of training rows.",
        },
        "overall": {
            "catboost": _binary_metrics(
                valid_actual,
                valid_catboost,
                cat_threshold,
            ),
            "urlnet": _binary_metrics(
                valid_labels,
                urlnet_scores,
                urlnet_threshold,
            ),
            "autoencoder_anomaly_only": _binary_metrics(
                valid_actual,
                valid_ae_errors,
                ae_threshold,
            ),
            "hybrid_without_autoencoder_override": _binary_metrics(
                valid_labels,
                hybrid_scores,
                ensemble_threshold,
            ),
            "hybrid_with_autoencoder_override": _binary_metrics(
                valid_labels,
                hybrid_scores,
                ensemble_threshold,
                predictions=hybrid_with_ae,
            ),
        },
        "autoencoder_reconstruction_error": {
            "is_probability": False,
            "legitimate": {
                "n": int(np.sum(valid_actual == 0)),
                "median": float(np.median(valid_ae_errors[valid_actual == 0])),
                "p95": float(np.quantile(valid_ae_errors[valid_actual == 0], 0.95)),
            },
            "phishing": {
                "n": int(np.sum(valid_actual == 1)),
                "median": float(np.median(valid_ae_errors[valid_actual == 1])),
                "p95": float(np.quantile(valid_ae_errors[valid_actual == 1], 0.95)),
            },
        },
        "decision_rule": (
            "Hybrid without AE: mean of CatBoost and URLNet phishing scores "
            ">= ensemble threshold; feature-invalid URLs use URLNet-only "
            "fallback. Hybrid with AE: that result OR (CatBoost flag AND AE "
            "anomaly) OR (URLNet flag AND AE anomaly)."
        ),
    }

    _save_candidate_models(
        catboost,
        urlnet,
        processor,
        autoencoder,
        scaler,
        ae_threshold,
    )
    VALIDATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with VALIDATION_RESULTS_PATH.open("x", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, allow_nan=False)
        file.write("\n")

    print(json.dumps(metrics, indent=2))
    print(f"Candidate artifacts saved under {CANDIDATE_DIR.relative_to(ROOT)}")
    print(
        "No independent test data, deployed model files, or runtime output "
        "contracts were changed."
    )


if __name__ == "__main__":
    main()
