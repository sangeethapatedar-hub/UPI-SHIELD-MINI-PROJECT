"""Compare CatBoost feature groups using a domain-separated training split.

This experiment reads only datasets/urls/url_dataset_train.csv. It does not
load the independent test set or integrate any model into the application.
Validation results are experimental, not estimates of real-world accuracy.
"""

import ipaddress
import json
import os
import sys
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlsplit

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backend.qr_analysis.url_features import extract_url_features

TRAIN_DATASET_PATH = os.path.join(
    ROOT, "datasets", "urls", "url_dataset_train.csv"
)
OUTPUT_ROOT = os.path.join(ROOT, "models", "feature_ablation")

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

FEATURE_ORDER = (
    "url_length",
    "domain_length",
    "path_segment_count",
    "path_character_count",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_question_marks",
    "num_equal",
    "num_at",
    "num_digits",
    "num_subdomains",
    "domain_label_count",
    "longest_label_length",
    "domain_digit_ratio",
    "domain_vowel_ratio",
    "domain_letter_ratio",
    "domain_entropy",
    "tld_length",
    "has_https",
    "has_ip",
    "has_obfuscation",
    "has_punycode",
    "has_suspicious_word",
    "has_query",
    "has_fragment",
)

REDUCED_STRUCTURAL_FEATURES = (
    "url_length",
    "path_segment_count",
    "path_character_count",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_question_marks",
    "num_equal",
    "num_at",
    "num_digits",
    "num_subdomains",
    "domain_label_count",
    "longest_label_length",
    "tld_length",
    "has_https",
    "has_ip",
    "has_obfuscation",
    "has_punycode",
    "has_query",
    "has_fragment",
)

HOSTNAME_LEXICAL_FEATURES = (
    "domain_length",
    "num_subdomains",
    "domain_label_count",
    "longest_label_length",
    "domain_digit_ratio",
    "domain_vowel_ratio",
    "domain_letter_ratio",
    "domain_entropy",
    "tld_length",
    "has_ip",
    "has_punycode",
    "has_obfuscation",
    "has_suspicious_word",
)

EXPERIMENTS = (
    {
        "name": "all",
        "description": "All 26 existing extractor features.",
        "features": FEATURE_ORDER,
    },
    {
        "name": "reduced_structural",
        "description": (
            "URL/path dimensions, punctuation counts, hostname shape, "
            "protocol, and structural flags. Excludes domain length/ratios/"
            "entropy and the suspicious-word feature."
        ),
        "features": REDUCED_STRUCTURAL_FEATURES,
    },
    {
        "name": "hostname_lexical",
        "description": (
            "Hostname length/shape/character ratios/entropy, IP and punycode "
            "flags, plus existing URL obfuscation and suspicious-word flags. "
            "Excludes URL/path lengths, URL-wide counts, and protocol/query/"
            "fragment flags."
        ),
        "features": HOSTNAME_LEXICAL_FEATURES,
    },
)

REQUIRED_COLUMNS = {
    "url",
    "label",
    "source",
    "registrable_domain",
}


def _domain_group(url, registrable_domain):
    try:
        hostname = (urlsplit(str(url).strip()).hostname or "")
    except ValueError as exc:
        raise ValueError(f"Cannot parse URL for domain grouping: {url!r}") from exc

    hostname = hostname.lower().rstrip(".")
    registrable_domain = str(registrable_domain).strip().lower().rstrip(".")

    if registrable_domain:
        return f"domain:{registrable_domain}"
    if not hostname:
        raise ValueError(f"URL has no hostname for domain grouping: {url!r}")

    try:
        ipaddress.ip_address(hostname)
        return f"ip:{hostname}"
    except ValueError:
        return f"host:{hostname}"


def _structure_groups(url, registrable_domain):
    try:
        parsed = urlsplit(str(url).strip())
    except ValueError as exc:
        raise ValueError(f"Cannot parse URL for structure grouping: {url!r}") from exc

    hostname = (parsed.hostname or "").lower().rstrip(".")
    is_ip = False
    try:
        ipaddress.ip_address(hostname)
        is_ip = True
    except ValueError:
        pass

    registrable_domain = str(registrable_domain).strip().lower().rstrip(".")
    if registrable_domain and hostname:
        subdomain_status = (
            "has_subdomain"
            if len(hostname.split(".")) > len(registrable_domain.split("."))
            else "no_subdomain"
        )
    else:
        subdomain_status = "unknown_subdomain"

    path_status = (
        "root_path" if not parsed.path.strip("/") else "nested_path"
    )
    query_status = (
        "has_query_parameters"
        if parse_qsl(parsed.query, keep_blank_values=True)
        else "no_query_parameters"
    )

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        scheme = "other"

    return {
        "scheme": scheme,
        "www": "www" if hostname.startswith("www.") else "not_www",
        "path": path_status,
        "query": query_status,
        "host_type": "ip" if is_ip else "hostname",
        "subdomain": subdomain_status,
    }


def _load_training_data():
    if not os.path.isfile(TRAIN_DATASET_PATH):
        raise FileNotFoundError(
            f"Training CSV not found: {TRAIN_DATASET_PATH}"
        )

    frame = pd.read_csv(TRAIN_DATASET_PATH, keep_default_na=False)
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(
            "Training CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if frame.empty:
        raise ValueError("Training CSV contains no rows.")
    if frame["url"].astype(str).str.strip().eq("").any():
        raise ValueError("Training CSV contains blank URLs; refusing partial data.")
    if frame["source"].astype(str).str.strip().eq("").any():
        raise ValueError("Training CSV contains blank source values.")

    try:
        numeric_labels = pd.to_numeric(frame["label"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Training CSV labels must be numeric 0/1 values.") from exc

    if not numeric_labels.isin([0, 1]).all():
        raise ValueError("Training CSV labels must contain only 0 and 1.")
    labels = numeric_labels.astype(int)

    if set(labels.unique()) != {0, 1}:
        raise ValueError(
            f"Expected both labels 0 and 1; found {sorted(labels.unique())}."
        )

    urls = frame["url"].astype(str)
    feature_rows = [extract_url_features(url) for url in urls]
    if any(tuple(row) != FEATURE_ORDER for row in feature_rows):
        raise RuntimeError(
            "The URL extractor feature names/order differ from the experiment schema."
        )
    features = pd.DataFrame(
        feature_rows,
        index=frame.index,
        columns=FEATURE_ORDER,
    )
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Feature extraction produced missing or non-finite values.")

    groups = pd.Series(
        [
            _domain_group(url, registrable_domain)
            for url, registrable_domain in frame[
                ["url", "registrable_domain"]
            ].itertuples(index=False, name=None)
        ],
        index=frame.index,
        name="domain_group",
    )
    structures = pd.DataFrame(
        [
            _structure_groups(url, registrable_domain)
            for url, registrable_domain in frame[
                ["url", "registrable_domain"]
            ].itertuples(index=False, name=None)
        ],
        index=frame.index,
    )

    metadata = pd.concat(
        [
            frame[["source"]].astype(str),
            structures,
        ],
        axis=1,
    )
    return features, labels, groups, metadata


def _metric_values(y_true, y_pred, phishing_probabilities):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    true_phishing = int(matrix[0, 0])
    missed_phishing = int(matrix[0, 1])
    false_phishing = int(matrix[1, 0])
    true_legitimate = int(matrix[1, 1])

    precision_denominator = true_phishing + false_phishing
    recall_denominator = true_phishing + missed_phishing
    false_positive_denominator = false_phishing + true_legitimate

    precision = (
        true_phishing / precision_denominator
        if precision_denominator else 0.0
    )
    recall = (
        true_phishing / recall_denominator
        if recall_denominator else 0.0
    )
    f1_denominator = precision + recall
    f1 = 2 * precision * recall / f1_denominator if f1_denominator else 0.0
    false_positive_rate = (
        false_phishing / false_positive_denominator
        if false_positive_denominator else None
    )

    y_binary = (np.asarray(y_true) == 0).astype(int)
    auc = (
        float(roc_auc_score(y_binary, phishing_probabilities))
        if len(np.unique(y_binary)) == 2
        else None
    )

    return {
        "rows": int(len(y_true)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "phishing_precision": float(precision),
        "phishing_recall": float(recall),
        "phishing_f1": float(f1),
        "roc_auc": auc,
        "false_positive_rate": (
            float(false_positive_rate)
            if false_positive_rate is not None else None
        ),
        "confusion_matrix_labels_0_1": matrix.tolist(),
    }


def _predict_phishing_probability(model, features):
    predictions = model.predict(features).astype(int).reshape(-1)
    probabilities = model.predict_proba(features)
    phishing_index = list(model.classes_).index(0)
    return predictions, probabilities[:, phishing_index]


def _evaluate_subgroups(y_true, predictions, probabilities, metadata):
    subgroup_results = []
    axes = ("source", "scheme", "www", "path", "query", "host_type", "subdomain")

    for axis in axes:
        for value in sorted(metadata[axis].astype(str).unique()):
            mask = metadata[axis].astype(str).to_numpy() == value
            if not mask.any():
                continue
            metrics = _metric_values(
                y_true[mask],
                predictions[mask],
                probabilities[mask],
            )
            subgroup_results.append(
                {
                    "axis": axis,
                    "group": value,
                    **metrics,
                }
            )
    return subgroup_results


def _new_output_directory():
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = os.path.join(OUTPUT_ROOT, f"run_{run_id}")
    os.makedirs(output_dir, exist_ok=False)
    return output_dir


def _print_metrics(label, metrics):
    auc = "n/a" if metrics["roc_auc"] is None else f'{metrics["roc_auc"]:.4f}'
    fpr = (
        "n/a"
        if metrics["false_positive_rate"] is None
        else f'{metrics["false_positive_rate"]:.4f}'
    )
    print(
        f'{label:<26} n={metrics["rows"]:>7} '
        f'acc={metrics["accuracy"]:.4f} '
        f'P0={metrics["phishing_precision"]:.4f} '
        f'R0={metrics["phishing_recall"]:.4f} '
        f'F10={metrics["phishing_f1"]:.4f} '
        f'AUC0={auc} FPR={fpr} '
        f'CM(true=0,1;pred=0,1)={metrics["confusion_matrix_labels_0_1"]}'
    )


def main():
    print("Loading training CSV only:", TRAIN_DATASET_PATH)
    features, labels, groups, metadata = _load_training_data()
    print("Rows:", len(features))
    print("Existing features:", len(FEATURE_ORDER))
    print("Label counts (0=Phishing, 1=Legitimate):")
    print(labels.value_counts().sort_index().to_string())

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )
    train_indices, validation_indices = next(
        splitter.split(features, labels, groups)
    )

    training_groups = set(groups.iloc[train_indices])
    validation_groups = set(groups.iloc[validation_indices])
    if not training_groups.isdisjoint(validation_groups):
        raise RuntimeError("Domain-separated split has overlapping domain groups.")

    y_train = labels.iloc[train_indices].to_numpy()
    y_validation = labels.iloc[validation_indices].to_numpy()
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_validation)) != {0, 1}:
        raise RuntimeError(
            "The domain-separated train/validation split must contain both labels."
        )

    print("\n========== DOMAIN-SEPARATED VALIDATION SPLIT ==========")
    print("Training rows:", len(train_indices))
    print("Validation rows:", len(validation_indices))
    print("Training domain groups:", len(training_groups))
    print("Validation domain groups:", len(validation_groups))
    print("Domain-group overlap:", len(training_groups & validation_groups))
    print("Validation label counts:")
    print(
        pd.Series(y_validation)
        .value_counts()
        .sort_index()
        .to_string()
    )
    print(
        "\nDisclaimer: these are validation results from the training CSV, "
        "not real-world accuracy estimates."
    )

    output_dir = _new_output_directory()
    all_features = set(FEATURE_ORDER)
    results = {
        "dataset": "datasets/urls/url_dataset_train.csv",
        "independent_test_dataset_loaded": False,
        "label_mapping": {"0": "Phishing", "1": "Legitimate"},
        "split": {
            "method": "GroupShuffleSplit",
            "group_key": (
                "stored registrable_domain; exact hostname or IP fallback "
                "when absent"
            ),
            "random_state": RANDOM_STATE,
            "validation_fraction": VALIDATION_SIZE,
            "training_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
            "training_domain_groups": int(len(training_groups)),
            "validation_domain_groups": int(len(validation_groups)),
            "domain_group_overlap": int(
                len(training_groups & validation_groups)
            ),
            "training_label_counts": {
                str(label): int(count)
                for label, count in zip(
                    *np.unique(y_train, return_counts=True)
                )
            },
            "validation_label_counts": {
                str(label): int(count)
                for label, count in zip(
                    *np.unique(y_validation, return_counts=True)
                )
            },
        },
        "training_settings": {
            "iterations": 1000,
            "depth": 8,
            "learning_rate": 0.05,
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "auto_class_weights": "Balanced",
            "random_seed": RANDOM_STATE,
            "early_stopping_rounds": 100,
            "use_best_model": True,
            "allow_writing_files": False,
            "thread_count": -1,
        },
        "experiments": [],
    }

    print("\n========== FEATURE GROUPS AND VALIDATION ==========")
    for experiment in EXPERIMENTS:
        name = experiment["name"]
        selected_features = list(experiment["features"])
        if not selected_features or not set(selected_features) <= all_features:
            raise RuntimeError(f"Invalid feature list for experiment {name}.")

        model = CatBoostClassifier(
            iterations=1000,
            depth=8,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="AUC",
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=100,
            allow_writing_files=False,
            thread_count=-1,
        )

        print(
            f"\n--- {name}: {len(selected_features)} features ---\n"
            f'{experiment["description"]}'
        )
        print("Included:", ", ".join(selected_features))
        excluded_features = [
            feature for feature in FEATURE_ORDER
            if feature not in selected_features
        ]
        print(
            "Excluded:",
            ", ".join(excluded_features) if excluded_features else "none",
        )

        model.fit(
            features.iloc[train_indices][selected_features],
            y_train,
            eval_set=(
                features.iloc[validation_indices][selected_features],
                y_validation,
            ),
            early_stopping_rounds=100,
            use_best_model=True,
        )

        validation_features = features.iloc[validation_indices][selected_features]
        predictions, probabilities = _predict_phishing_probability(
            model, validation_features
        )
        overall_metrics = _metric_values(
            y_validation,
            predictions,
            probabilities,
        )
        subgroup_results = _evaluate_subgroups(
            y_validation,
            predictions,
            probabilities,
            metadata.iloc[validation_indices].reset_index(drop=True),
        )

        model_filename = f"url_feature_ablation_{name}.cbm"
        model_path = os.path.join(output_dir, model_filename)
        model.save_model(model_path)

        experiment_result = {
            "name": name,
            "description": experiment["description"],
            "included_features": selected_features,
            "excluded_features": excluded_features,
            "best_iteration": int(model.best_iteration_),
            "model_file": model_filename,
            "overall": overall_metrics,
            "subgroups": subgroup_results,
        }
        results["experiments"].append(experiment_result)

        _print_metrics("OVERALL", overall_metrics)
        print("Validation breakdown (phishing is positive class 0):")
        for subgroup in subgroup_results:
            segment = f'{subgroup["axis"]}={subgroup["group"]}'
            _print_metrics(segment, subgroup)

    result_path = os.path.join(output_dir, "validation_results.json")
    with open(result_path, "w", encoding="utf-8") as result_file:
        json.dump(results, result_file, indent=2, allow_nan=False)

    print("\nSaved experimental models and validation report under:")
    print(output_dir)
    print("Results JSON:", result_path)
    print(
        "No independent test data was loaded, no existing model was replaced, "
        "and no model was integrated into the runtime classifier."
    )


if __name__ == "__main__":
    main()
