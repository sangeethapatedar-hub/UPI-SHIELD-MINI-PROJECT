import json
import math
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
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
sys.path.insert(0, str(ROOT))

from backend.qr_analysis.url_features import extract_url_features


TRAIN_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_train.csv"
TEST_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_test.csv"
MODEL_PATH = ROOT / "models" / "url_catboost_final.cbm"
FEATURE_METADATA_PATH = (
    ROOT / "models" / "url_catboost_final_features.json"
)

MODEL_PARAMETERS = {
    "iterations": 1000,
    "depth": 8,
    "learning_rate": 0.05,
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "auto_class_weights": "Balanced",
    "random_seed": 42,
    "verbose": 100,
    "allow_writing_files": False,
    "thread_count": -1,
}

REQUIRED_COLUMNS = {"url", "label", "registrable_domain"}
LABEL_MAPPING = {"0": "Phishing", "1": "Legitimate"}


def load_dataset(path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing required columns: "
            f"{sorted(missing_columns)}"
        )
    if frame.empty:
        raise ValueError(f"Dataset is empty: {path}")

    frame["url"] = frame["url"].str.strip()
    if frame["url"].eq("").any():
        raise ValueError(f"{path.name} contains empty URLs.")
    if frame["url"].duplicated().any():
        duplicate_count = int(frame["url"].duplicated().sum())
        raise ValueError(
            f"{path.name} contains {duplicate_count} duplicate URLs."
        )

    try:
        numeric_labels = pd.to_numeric(frame["label"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{path.name} contains non-numeric labels."
        ) from error

    if not np.equal(numeric_labels, np.floor(numeric_labels)).all():
        raise ValueError(f"{path.name} contains non-integer labels.")

    frame["label"] = numeric_labels.astype(int)
    unexpected_labels = set(frame["label"].unique()) - {0, 1}
    if unexpected_labels:
        raise ValueError(
            f"{path.name} contains unsupported labels: "
            f"{sorted(unexpected_labels)}"
        )

    return frame


def get_domain_groups(frame):
    groups = set()

    for url, registrable_domain in zip(
        frame["url"],
        frame["registrable_domain"],
    ):
        registrable_domain = str(registrable_domain).strip().lower()
        if registrable_domain:
            groups.add(f"domain:{registrable_domain}")
            continue

        hostname = (urlsplit(url).hostname or "").lower().rstrip(".")
        if not hostname:
            raise ValueError(f"URL has no hostname: {url}")
        groups.add(f"host:{hostname}")

    return groups


def extract_feature_matrix(urls, expected_feature_names=None):
    rows = []
    feature_names = expected_feature_names

    for index, url in enumerate(urls):
        features = extract_url_features(url)
        current_names = list(features.keys())

        if feature_names is None:
            feature_names = current_names
        elif current_names != feature_names:
            raise ValueError(
                f"Feature names or order changed at row {index}: {url}"
            )

        if not all(math.isfinite(float(value)) for value in features.values()):
            raise ValueError(f"Non-finite URL feature value for: {url}")

        rows.append(features)

    if not rows or feature_names is None:
        raise ValueError("No URL features were extracted.")

    matrix = pd.DataFrame.from_records(rows, columns=feature_names)
    if list(matrix.columns) != feature_names:
        raise RuntimeError("Feature matrix column order does not match.")

    return matrix, feature_names


def verify_dataset_split(train_frame, test_frame):
    shared_urls = set(train_frame["url"]) & set(test_frame["url"])
    if shared_urls:
        raise ValueError(
            f"Train/test datasets share {len(shared_urls)} URLs."
        )

    shared_domains = (
        get_domain_groups(train_frame) & get_domain_groups(test_frame)
    )
    if shared_domains:
        raise ValueError(
            "Train/test datasets share "
            f"{len(shared_domains)} registrable-domain groups."
        )

    if set(train_frame["label"].unique()) != {0, 1}:
        raise ValueError("Training data must contain both labels 0 and 1.")
    if set(test_frame["label"].unique()) != {0, 1}:
        raise ValueError("Test data must contain both labels 0 and 1.")


def ensure_new_output_paths():
    existing = [
        path for path in (MODEL_PATH, FEATURE_METADATA_PATH)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output file(s): "
            + ", ".join(str(path) for path in existing)
        )


def evaluate_once(model, X_test, y_test):
    probabilities = model.predict_proba(X_test)
    classes = list(model.classes_)
    if 0 not in classes:
        raise ValueError("Trained model does not include phishing label 0.")

    predictions = np.asarray(classes)[
        np.argmax(probabilities, axis=1)
    ].astype(int)
    phishing_index = classes.index(0)
    phishing_probabilities = probabilities[:, phishing_index]

    actual_phishing = (y_test == 0).astype(int)
    predicted_phishing = (predictions == 0).astype(int)

    matrix = confusion_matrix(
        actual_phishing,
        predicted_phishing,
        labels=[0, 1],
    )
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )
    false_negative_rate = (
        false_negative / (false_negative + true_positive)
        if false_negative + true_positive
        else 0.0
    )

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "phishing_precision": float(
            precision_score(
                actual_phishing,
                predicted_phishing,
                zero_division=0,
            )
        ),
        "phishing_recall": float(
            recall_score(
                actual_phishing,
                predicted_phishing,
                zero_division=0,
            )
        ),
        "phishing_f1": float(
            f1_score(
                actual_phishing,
                predicted_phishing,
                zero_division=0,
            )
        ),
        "phishing_roc_auc": float(
            roc_auc_score(actual_phishing, phishing_probabilities)
        ),
        "confusion_matrix_actual_predicted_order": [
            "Legitimate",
            "Phishing",
        ],
        "confusion_matrix": matrix.tolist(),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
    }


def main():
    ensure_new_output_paths()

    train_frame = load_dataset(TRAIN_DATASET_PATH)
    test_frame = load_dataset(TEST_DATASET_PATH)
    verify_dataset_split(train_frame, test_frame)

    X_train, feature_names = extract_feature_matrix(
        train_frame["url"].tolist()
    )
    X_test, test_feature_names = extract_feature_matrix(
        test_frame["url"].tolist(),
        expected_feature_names=feature_names,
    )
    if test_feature_names != feature_names:
        raise ValueError("Train and test feature ordering differs.")

    y_train = train_frame["label"]
    y_test = test_frame["label"]

    print("Training rows:", len(train_frame))
    print("Training label counts:", y_train.value_counts().sort_index().to_dict())
    print("Independent test rows:", len(test_frame))
    print("Independent test label counts:", y_test.value_counts().sort_index().to_dict())
    print("Feature count:", len(feature_names))
    print("Feature order:", feature_names)
    print("CatBoost parameters:", MODEL_PARAMETERS)

    model = CatBoostClassifier(**MODEL_PARAMETERS)
    model.fit(X_train, y_train)

    # This is the only evaluation of the independent test dataset.
    metrics = evaluate_once(model, X_test, y_test)
    print("Independent test metrics:")
    print(json.dumps(metrics, indent=2))

    ensure_new_output_paths()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))

    metadata = {
        "model_file": MODEL_PATH.name,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "label_mapping": LABEL_MAPPING,
        "training_dataset": str(TRAIN_DATASET_PATH.relative_to(ROOT)),
        "independent_test_dataset": str(
            TEST_DATASET_PATH.relative_to(ROOT)
        ),
        "test_set_used_for_fitting_or_tuning": False,
        "training_parameters": MODEL_PARAMETERS,
        "independent_test_metrics": metrics,
    }
    with FEATURE_METADATA_PATH.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("Model saved:", MODEL_PATH)
    print("Feature metadata saved:", FEATURE_METADATA_PATH)


if __name__ == "__main__":
    main()
