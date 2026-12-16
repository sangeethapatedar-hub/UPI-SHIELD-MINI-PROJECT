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
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.qr_analysis.url_features import extract_url_features


TRAIN_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_train.csv"
MODEL_PATH = ROOT / "models" / "url_catboost_weighted.cbm"
FEATURE_METADATA_PATH = (
    ROOT / "models" / "url_catboost_weighted_features.json"
)

RANDOM_SEED = 42
VALIDATION_SIZE = 0.2
EARLY_STOPPING_ROUNDS = 100

MODEL_PARAMETERS = {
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

REQUIRED_COLUMNS = {"url", "label", "source", "registrable_domain"}
SOURCE_WEIGHTS = {
    frozenset({"phiusiil_clean"}): 0.909529,
    frozenset({"phreshphish_train"}): 2.728586,
    frozenset({"phiusiil_clean", "phreshphish_train"}): 1.819057,
}


def load_training_dataset():
    if not TRAIN_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_DATASET_PATH}"
        )

    frame = pd.read_csv(
        TRAIN_DATASET_PATH,
        dtype=str,
        keep_default_na=False,
    )
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(
            "Training dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )
    if frame.empty:
        raise ValueError("Training dataset is empty.")

    frame["url"] = frame["url"].str.strip()
    if frame["url"].eq("").any():
        raise ValueError("Training dataset contains empty URLs.")
    if frame["url"].duplicated().any():
        raise ValueError("Training dataset contains duplicate URLs.")

    try:
        numeric_labels = pd.to_numeric(frame["label"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Training dataset contains non-numeric labels."
        ) from error

    if not np.equal(numeric_labels, np.floor(numeric_labels)).all():
        raise ValueError("Training dataset contains non-integer labels.")

    frame["label"] = numeric_labels.astype(int)
    if set(frame["label"].unique()) != {0, 1}:
        raise ValueError("Training dataset must contain labels 0 and 1.")

    frame["source"] = frame["source"].str.strip()
    for source in frame["source"]:
        get_source_tokens(source)

    return frame


def get_source_tokens(source):
    tokens = frozenset(
        token.strip()
        for token in str(source).split(";")
        if token.strip()
    )
    if tokens not in SOURCE_WEIGHTS:
        raise ValueError(f"Unsupported dataset source value: {source!r}")
    return tokens


def get_domain_group(url, registrable_domain):
    registrable_domain = str(registrable_domain).strip().lower()
    if registrable_domain:
        return f"domain:{registrable_domain}"

    hostname = (urlsplit(url).hostname or "").lower().rstrip(".")
    if not hostname:
        raise ValueError(f"URL has no hostname: {url}")
    return f"host:{hostname}"


def split_by_domain(frame):
    groups = [
        get_domain_group(url, domain)
        for url, domain in zip(frame["url"], frame["registrable_domain"])
    ]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
    )
    train_positions, validation_positions = next(
        splitter.split(frame, frame["label"], groups)
    )

    train_frame = frame.iloc[train_positions].reset_index(drop=True)
    validation_frame = frame.iloc[validation_positions].reset_index(drop=True)
    train_groups = {groups[index] for index in train_positions}
    validation_groups = {groups[index] for index in validation_positions}

    if train_groups & validation_groups:
        raise RuntimeError("Training and validation domains overlap.")
    if set(train_frame["url"]) & set(validation_frame["url"]):
        raise RuntimeError("Training and validation URLs overlap.")
    for split_name, split_frame in (
        ("training", train_frame),
        ("validation", validation_frame),
    ):
        if set(split_frame["label"].unique()) != {0, 1}:
            raise ValueError(
                f"{split_name.capitalize()} split must contain labels 0 and 1."
            )

    return train_frame, validation_frame


def sample_weight_for(label, source):
    source_tokens = get_source_tokens(source)
    if label == 0:
        return 1.0
    return SOURCE_WEIGHTS[source_tokens]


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


def print_weight_totals(frame, sample_weights, split_name):
    summary = frame[["source", "label"]].copy()
    summary["sample_weight"] = sample_weights
    summary["weight_total"] = summary["sample_weight"]

    class_totals = summary.groupby("label").agg(
        rows=("sample_weight", "size"),
        weight_total=("weight_total", "sum"),
    )
    source_totals = summary.groupby(["source", "label"]).agg(
        rows=("sample_weight", "size"),
        weight_total=("weight_total", "sum"),
    )

    print(f"{split_name} class-wise sample-weight totals:")
    print(class_totals.to_string())
    print(f"{split_name} source-wise sample-weight totals:")
    print(source_totals.to_string())


def evaluate_validation_once(model, X_validation, y_validation):
    probabilities = model.predict_proba(X_validation)
    classes = list(model.classes_)
    if 0 not in classes:
        raise ValueError("Trained model does not include phishing label 0.")

    predictions = np.asarray(classes)[
        np.argmax(probabilities, axis=1)
    ].astype(int)
    phishing_probabilities = probabilities[:, classes.index(0)]
    actual_phishing = (y_validation == 0).astype(int)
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

    return {
        "accuracy": float(accuracy_score(y_validation, predictions)),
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
    }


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


def main():
    ensure_new_output_paths()
    frame = load_training_dataset()
    train_frame, validation_frame = split_by_domain(frame)

    train_weights = np.asarray(
        [
            sample_weight_for(label, source)
            for label, source in zip(train_frame["label"], train_frame["source"])
        ],
        dtype=float,
    )
    print("Training rows:", len(train_frame))
    print("Training label counts:", train_frame["label"].value_counts().sort_index().to_dict())
    print("Validation rows:", len(validation_frame))
    print("Validation label counts:", validation_frame["label"].value_counts().sort_index().to_dict())
    print("Training rows by source and label:")
    print(
        train_frame.groupby(["source", "label"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )
    print_weight_totals(train_frame, train_weights, "Training")

    X_train, feature_names = extract_feature_matrix(
        train_frame["url"].tolist()
    )
    X_validation, validation_feature_names = extract_feature_matrix(
        validation_frame["url"].tolist(),
        expected_feature_names=feature_names,
    )
    if validation_feature_names != feature_names:
        raise ValueError("Training and validation feature ordering differs.")

    y_train = train_frame["label"]
    y_validation = validation_frame["label"]
    print("Feature count:", len(feature_names))
    print("CatBoost parameters:", MODEL_PARAMETERS)

    model = CatBoostClassifier(**MODEL_PARAMETERS)
    model.fit(
        X_train,
        y_train,
        sample_weight=train_weights,
        eval_set=(X_validation, y_validation),
        use_best_model=True,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose=100,
    )

    metrics = evaluate_validation_once(
        model,
        X_validation,
        y_validation,
    )
    print("UNWEIGHTED DOMAIN-SEPARATED VALIDATION METRICS")
    print(json.dumps(metrics, indent=2))

    ensure_new_output_paths()
    model.save_model(str(MODEL_PATH))

    metadata = {
        "model_file": MODEL_PATH.name,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "label_mapping": {"0": "Phishing", "1": "Legitimate"},
        "training_dataset": str(TRAIN_DATASET_PATH.relative_to(ROOT)),
        "validation_split": {
            "method": "GroupShuffleSplit",
            "group_column": "registrable_domain",
            "exact_host_fallback_for_blank_domain": True,
            "validation_fraction": VALIDATION_SIZE,
            "random_seed": RANDOM_SEED,
        },
        "independent_test_dataset_loaded": False,
        "sample_weights": {
            "phiusiil_clean_only_legitimate": 0.909529,
            "phreshphish_train_only_legitimate": 2.728586,
            "shared_source_legitimate": 1.819057,
            "phishing": 1.0,
        },
        "training_parameters": MODEL_PARAMETERS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "validation_metrics": metrics,
    }
    with FEATURE_METADATA_PATH.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("Model saved:", MODEL_PATH)
    print("Feature metadata saved:", FEATURE_METADATA_PATH)


if __name__ == "__main__":
    main()
