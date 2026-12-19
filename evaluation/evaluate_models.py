"""Read-only evaluation of the saved URL models on the independent test set."""

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.qr_analysis.url_features_v2 import FEATURE_NAMES, extract_url_features
from backend.urlnet.predict import (
    DEFAULT_MODEL_PATH as URLNET_MODEL_PATH,
    DEFAULT_PREPROCESSOR_PATH as URLNET_PREPROCESSOR_PATH,
    URLNetPredictor,
)
from scripts.train_hybrid_v2 import URLAutoencoder


TEST_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_test.csv"
CATBOOST_PATH = ROOT / "models" / "url_catboost_v2.cbm"
AUTOENCODER_PATH = ROOT / "models" / "url_autoencoder_v2.pth"
SCALER_PATH = ROOT / "models" / "url_autoencoder_v2_scaler.pkl"
THRESHOLDS_PATH = ROOT / "models" / "hybrid_thresholds_v2.json"
RESULTS_PATH = ROOT / "evaluation" / "results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
WARNING = (
    "This is an evaluation on the independent test set. Do not use these "
    "results for threshold tuning."
)


def _load_thresholds() -> dict[str, float]:
    with THRESHOLDS_PATH.open("r", encoding="utf-8") as file:
        raw_thresholds = json.load(file)

    required = (
        "catboost_phishing_threshold",
        "urlnet_phishing_threshold",
        "ensemble_phishing_threshold",
        "autoencoder_anomaly_threshold",
    )
    missing = [key for key in required if key not in raw_thresholds]
    if missing:
        raise KeyError(f"Missing required thresholds: {', '.join(missing)}")
    return {key: float(raw_thresholds[key]) for key in required}


def _load_autoencoder():
    checkpoint = torch.load(
        AUTOENCODER_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    input_size = checkpoint["input_size"]
    checkpoint_features = checkpoint.get("feature_names")
    if input_size != len(FEATURE_NAMES):
        raise ValueError(
            f"Autoencoder expects {input_size} features, "
            f"but the current schema has {len(FEATURE_NAMES)}."
        )
    if checkpoint_features is not None and tuple(checkpoint_features) != FEATURE_NAMES:
        raise ValueError("Autoencoder checkpoint feature order does not match.")

    scaler = joblib.load(SCALER_PATH)
    if getattr(scaler, "n_features_in_", None) != len(FEATURE_NAMES):
        raise ValueError("Autoencoder scaler feature count does not match.")
    scaler_features = getattr(scaler, "feature_names_in_", None)
    if scaler_features is not None and tuple(scaler_features) != FEATURE_NAMES:
        raise ValueError("Autoencoder scaler feature order does not match.")

    model = URLAutoencoder(input_size).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, scaler


def _featurize_urls(urls: list[str]) -> tuple[pd.DataFrame, list[int], Counter]:
    rows = []
    valid_indices = []
    errors = Counter()
    for index, url in enumerate(urls):
        try:
            rows.append(extract_url_features(url))
            valid_indices.append(index)
        except ValueError as error:
            errors[str(error)] += 1
    features = pd.DataFrame(rows, columns=list(FEATURE_NAMES))
    return features, valid_indices, errors


def _urlnet_probabilities(predictor: URLNetPredictor, urls: list[str]) -> np.ndarray:
    """Batch the loaded predictor model while retaining its preprocessor and class mapping."""
    char_sequences, word_sequences = predictor.processor.transform(urls)
    device = next(predictor.model.parameters()).device
    probabilities = []
    predictor.model.eval()
    with torch.inference_mode():
        for start in range(0, len(urls), BATCH_SIZE):
            char_tensor = torch.tensor(
                char_sequences[start : start + BATCH_SIZE],
                dtype=torch.long,
                device=device,
            )
            word_tensor = torch.tensor(
                word_sequences[start : start + BATCH_SIZE],
                dtype=torch.long,
                device=device,
            )
            logits = predictor.model(char_tensor, word_tensor)
            if logits.ndim != 2 or logits.shape[1] != 2:
                raise ValueError("URLNet checkpoint must produce two class logits.")
            batch_probabilities = torch.softmax(logits, dim=1)[:, 1]
            probabilities.extend(batch_probabilities.cpu().tolist())
    return np.asarray(probabilities, dtype=float)


def _reconstruction_errors(
    model: URLAutoencoder,
    scaler,
    features: pd.DataFrame,
) -> np.ndarray:
    scaled = scaler.transform(features)
    errors = []
    with torch.inference_mode():
        for start in range(0, len(scaled), BATCH_SIZE):
            batch = torch.tensor(
                scaled[start : start + BATCH_SIZE],
                dtype=torch.float32,
                device=DEVICE,
            )
            reconstructed = model(batch)
            batch_errors = torch.mean(
                (reconstructed - batch) ** 2,
                dim=1,
            )
            errors.extend(batch_errors.cpu().tolist())
    return np.asarray(errors, dtype=float)


def _binary_metrics(
    actual: np.ndarray,
    scores: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    if len(actual) != len(scores) or len(actual) != len(predicted):
        raise ValueError("Metric inputs must have equal lengths.")
    if not len(actual):
        return {
            "n": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "false_positive_rate": None,
            "false_negative_rate": None,
            "confusion_matrix_actual_legitimate_phishing_predicted_legitimate_phishing": [
                [0, 0],
                [0, 0],
            ],
        }

    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    auc = (
        float(roc_auc_score(actual, scores))
        if len(np.unique(actual)) == 2
        else None
    )
    return {
        "n": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": auc,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
        "confusion_matrix_actual_legitimate_phishing_predicted_legitimate_phishing": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
    }


def _score_model(
    actual_all: np.ndarray,
    scores_all: np.ndarray,
    predictions_all: np.ndarray,
    evaluation_mask: np.ndarray,
) -> dict:
    return _binary_metrics(
        actual_all[evaluation_mask],
        scores_all[evaluation_mask],
        predictions_all[evaluation_mask],
    )


def _error_distribution(values: np.ndarray) -> dict:
    if not len(values):
        return {"n": 0}
    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "std_dev": float(np.std(values)),
        "min": float(np.min(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "p75": float(np.quantile(values, 0.75)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def _source_masks(frame: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    if "source" not in frame.columns:
        return {}, {}

    source_values = frame["source"].astype(str)
    memberships: dict[str, np.ndarray] = {}
    value_masks: dict[str, np.ndarray] = {}
    aliases = {
        "phiusiil_clean": "PhiUSIIL",
        "phreshphish_train": "PhreshPhish",
        "phreshphish_test": "PhreshPhish",
    }
    for source_value in sorted(source_values.unique()):
        value_masks[source_value] = source_values.eq(source_value).to_numpy()
    for row_sources in source_values:
        for raw_source in row_sources.split(";"):
            display_source = aliases.get(raw_source, raw_source)
            if display_source not in memberships:
                memberships[display_source] = np.zeros(len(frame), dtype=bool)
    for index, row_sources in enumerate(source_values):
        for raw_source in row_sources.split(";"):
            display_source = aliases.get(raw_source, raw_source)
            memberships[display_source][index] = True
    return memberships, value_masks


def _summarize_by_source(
    frame: pd.DataFrame,
    actual: np.ndarray,
    model_inputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    feature_valid_mask: np.ndarray,
    ae_errors: np.ndarray,
) -> tuple[dict, dict]:
    source_memberships, source_values = _source_masks(frame)
    metrics_by_source = {}
    distributions_by_source = {}

    for group_name, masks in (
        ("dataset_source", source_memberships),
        ("source_value", source_values),
    ):
        grouped_metrics = {}
        grouped_distributions = {}
        for source_name, source_mask in masks.items():
            grouped_metrics[source_name] = {}
            for model_name, (scores, predictions, valid_mask) in model_inputs.items():
                eligible = source_mask & valid_mask
                grouped_metrics[source_name][model_name] = _score_model(
                    actual,
                    scores,
                    predictions,
                    eligible,
                )

            valid_source = source_mask & feature_valid_mask
            legitimate_errors = ae_errors[
                valid_source & (actual == 0)
            ]
            phishing_errors = ae_errors[
                valid_source & (actual == 1)
            ]
            grouped_distributions[source_name] = {
                "legitimate": _error_distribution(legitimate_errors),
                "phishing": _error_distribution(phishing_errors),
            }
        metrics_by_source[group_name] = grouped_metrics
        distributions_by_source[group_name] = grouped_distributions
    return metrics_by_source, distributions_by_source


def main() -> None:
    print(f"WARNING: {WARNING}")
    if RESULTS_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results file: {RESULTS_PATH}"
        )

    required_paths = (
        TEST_DATASET_PATH,
        CATBOOST_PATH,
        AUTOENCODER_PATH,
        SCALER_PATH,
        THRESHOLDS_PATH,
    )
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Required evaluation artifact(s) missing: " + ", ".join(missing_paths)
        )

    thresholds = _load_thresholds()
    frame = pd.read_csv(TEST_DATASET_PATH, dtype=str, keep_default_na=False)
    required_columns = {"url", "label"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            "Test CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    try:
        csv_labels = frame["label"].astype(int).to_numpy()
    except ValueError as error:
        raise ValueError("Test labels must be integer values 0 or 1.") from error
    if not np.isin(csv_labels, [0, 1]).all():
        raise ValueError("Test labels must use 0=Phishing and 1=Legitimate.")

    urls = frame["url"].astype(str).tolist()
    actual_phishing = (csv_labels == 0).astype(int)

    features, valid_indices, feature_errors = _featurize_urls(urls)
    feature_valid_mask = np.zeros(len(frame), dtype=bool)
    feature_valid_mask[valid_indices] = True
    if not valid_indices:
        raise ValueError("No test URLs produced valid v2 model features.")
    valid_actual = actual_phishing[feature_valid_mask]

    catboost = CatBoostClassifier()
    catboost.load_model(str(CATBOOST_PATH))
    catboost_classes = list(catboost.classes_)
    if 0 not in catboost_classes:
        raise ValueError("CatBoost model does not contain phishing class label 0.")
    if tuple(catboost.feature_names_) != FEATURE_NAMES:
        raise ValueError("CatBoost feature order does not match the v2 schema.")
    catboost_phishing_index = catboost_classes.index(0)
    catboost_valid_scores = catboost.predict_proba(features)[
        :, catboost_phishing_index
    ]

    urlnet = URLNetPredictor()
    urlnet_scores = _urlnet_probabilities(urlnet, urls)

    autoencoder, scaler = _load_autoencoder()
    ae_valid_errors = _reconstruction_errors(autoencoder, scaler, features)

    if not (
        len(valid_indices)
        == len(catboost_valid_scores)
        == len(ae_valid_errors)
    ):
        raise RuntimeError("Feature-valid model outputs are not row-aligned.")
    if not np.isfinite(catboost_valid_scores).all():
        raise ValueError("CatBoost produced non-finite phishing scores.")
    if not np.isfinite(urlnet_scores).all():
        raise ValueError("URLNet produced non-finite phishing scores.")
    if not np.isfinite(ae_valid_errors).all():
        raise ValueError("Autoencoder produced non-finite reconstruction errors.")

    catboost_scores = np.full(len(frame), np.nan, dtype=float)
    catboost_scores[feature_valid_mask] = catboost_valid_scores
    ae_errors = np.full(len(frame), np.nan, dtype=float)
    ae_errors[feature_valid_mask] = ae_valid_errors

    catboost_predictions = np.zeros(len(frame), dtype=int)
    catboost_predictions[feature_valid_mask] = (
        catboost_valid_scores >= thresholds["catboost_phishing_threshold"]
    ).astype(int)
    urlnet_predictions = (
        urlnet_scores >= thresholds["urlnet_phishing_threshold"]
    ).astype(int)
    ae_predictions = np.zeros(len(frame), dtype=int)
    ae_predictions[feature_valid_mask] = (
        ae_valid_errors >= thresholds["autoencoder_anomaly_threshold"]
    ).astype(int)

    ensemble_scores = urlnet_scores.copy()
    ensemble_scores[feature_valid_mask] = (
        0.5 * catboost_valid_scores
        + 0.5 * urlnet_scores[feature_valid_mask]
    )
    hybrid_without_ae = (
        ensemble_scores >= thresholds["ensemble_phishing_threshold"]
    ).astype(int)

    hybrid_with_ae = hybrid_without_ae.copy()
    valid_positions = np.flatnonzero(feature_valid_mask)
    catboost_flags = catboost_predictions[feature_valid_mask].astype(bool)
    urlnet_flags = (
        urlnet_scores[feature_valid_mask]
        >= thresholds["urlnet_phishing_threshold"]
    )
    ae_flags = ae_predictions[feature_valid_mask].astype(bool)
    hybrid_with_ae[valid_positions] = (
        hybrid_without_ae[valid_positions].astype(bool)
        | (catboost_flags & ae_flags)
        | (urlnet_flags & ae_flags)
    ).astype(int)

    all_rows = np.ones(len(frame), dtype=bool)
    model_inputs = {
        "catboost": (
            catboost_scores,
            catboost_predictions,
            feature_valid_mask,
        ),
        "urlnet": (
            urlnet_scores,
            urlnet_predictions,
            all_rows,
        ),
        "autoencoder_anomaly_only": (
            ae_errors,
            ae_predictions,
            feature_valid_mask,
        ),
        "hybrid_without_autoencoder_override": (
            ensemble_scores,
            hybrid_without_ae,
            all_rows,
        ),
        "hybrid_with_autoencoder_override": (
            ensemble_scores,
            hybrid_with_ae,
            all_rows,
        ),
    }
    overall_metrics = {}
    for model_name, (scores, predictions, valid_mask) in model_inputs.items():
        overall_metrics[model_name] = _score_model(
            actual_phishing,
            scores,
            predictions,
            valid_mask,
        )

    distributions = {
        "score_semantics": (
            "Reconstruction error is an anomaly score, not a calibrated "
            "phishing probability."
        ),
        "legitimate": _error_distribution(
            ae_valid_errors[valid_actual == 0]
        ),
        "phishing": _error_distribution(
            ae_valid_errors[valid_actual == 1]
        ),
    }
    source_metrics, source_distributions = _summarize_by_source(
        frame,
        actual_phishing,
        model_inputs,
        feature_valid_mask,
        ae_errors,
    )

    result = {
        "warning": WARNING,
        "evaluation_type": "independent_test_set; no threshold tuning performed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(TEST_DATASET_PATH.relative_to(ROOT)),
            "total_rows": int(len(frame)),
            "csv_label_mapping": {
                "0": "Phishing",
                "1": "Legitimate",
            },
            "evaluation_target_mapping": {
                "0": "Legitimate",
                "1": "Phishing",
            },
            "feature_valid_rows": int(feature_valid_mask.sum()),
            "feature_invalid_rows": int((~feature_valid_mask).sum()),
            "feature_errors": dict(feature_errors),
            "sources_present": (
                sorted(frame["source"].astype(str).unique().tolist())
                if "source" in frame.columns
                else None
            ),
        },
        "model_artifacts": {
            "catboost": str(CATBOOST_PATH.relative_to(ROOT)),
            "urlnet": {
                "loaded_with": "backend.urlnet.predict.URLNetPredictor",
                "model": str(URLNET_MODEL_PATH.relative_to(ROOT)),
                "preprocessor": str(URLNET_PREPROCESSOR_PATH.relative_to(ROOT)),
            },
            "autoencoder": str(AUTOENCODER_PATH.relative_to(ROOT)),
            "autoencoder_scaler": str(SCALER_PATH.relative_to(ROOT)),
        },
        "thresholds_used_without_tuning": thresholds,
        "decision_rules": {
            "positive_class": "Phishing (evaluation target 1)",
            "catboost": "CatBoost probability for CSV class 0 >= catboost_phishing_threshold",
            "urlnet": "URLNet softmax probability at output class index 1 >= urlnet_phishing_threshold",
            "autoencoder_anomaly_only": "Reconstruction error >= autoencoder_anomaly_threshold; anomaly score is not a probability",
            "hybrid_probability": "0.5 * CatBoost phishing probability + 0.5 * URLNet phishing probability for feature-valid URLs",
            "hybrid_without_autoencoder_override": (
                "Hybrid probability >= ensemble_phishing_threshold; feature-invalid "
                "URLs use URLNet probability, matching the runtime fallback."
            ),
            "hybrid_with_autoencoder_override": (
                "Hybrid without override OR (CatBoost flag AND AE anomaly flag) "
                "OR (URLNet flag AND AE anomaly flag); feature-invalid URLs use "
                "the URLNet-only runtime fallback."
            ),
        },
        "overall_metrics": overall_metrics,
        "autoencoder_reconstruction_error_distributions": distributions,
        "by_source_metrics": source_metrics,
        "autoencoder_reconstruction_error_distributions_by_source": (
            source_distributions
        ),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")

    print(f"Evaluated {len(frame)} independent test rows.")
    print(
        f"Feature-valid rows: {int(feature_valid_mask.sum())}; "
        f"feature-invalid rows (URLNet-only hybrid fallback): "
        f"{int((~feature_valid_mask).sum())}."
    )
    print(json.dumps({
        "overall_metrics": overall_metrics,
        "autoencoder_reconstruction_error_distributions": distributions,
        "by_source_metrics": source_metrics,
    }, indent=2))
    print(f"Saved results to {RESULTS_PATH.relative_to(ROOT)}")
    print(f"WARNING: {WARNING}")


if __name__ == "__main__":
    main()