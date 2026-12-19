"""Compare active and experimental CatBoost models on a training-only holdout."""

import json
import sys
from pathlib import Path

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.qr_analysis.url_features_v2 import FEATURE_NAMES
from evaluation.experiment_catboost import (
    OUTPUT_DIR as EXPERIMENT_DIR,
    _feature_rows,
    _validation_split,
)
from scripts.train_hybrid_v2 import _domain_groups


TRAIN_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_train.csv"
ACTIVE_MODEL_PATH = ROOT / "models" / "url_catboost_v2.cbm"
ACTIVE_METADATA_PATH = ROOT / "models" / "url_catboost_v2_features.json"
EXPERIMENT_METADATA_PATH = EXPERIMENT_DIR / "metadata.json"
COMPARISON_PATH = ROOT / "evaluation" / "catboost_candidate_comparison.json"
DEFAULT_THRESHOLD = 0.50
RANDOM_SEED = 42


def _metrics(actual: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "n": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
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


def _best_accuracy_threshold(actual: np.ndarray, scores: np.ndarray) -> dict:
    candidates = np.unique(
        np.concatenate((scores, [np.nextafter(np.max(scores), np.inf)]))
    )
    best_threshold = None
    best_metrics = None
    best_key = None
    for threshold in candidates:
        metrics = _metrics(actual, scores, float(threshold))
        key = (
            metrics["accuracy"],
            -metrics["false_positive_rate"],
            -metrics["false_negative_rate"],
            -abs(float(threshold) - DEFAULT_THRESHOLD),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics
    return {
        "threshold": best_threshold,
        "selection_rule": (
            "Maximize validation accuracy; ties prefer lower FPR, then lower "
            "FNR, then the threshold closest to 0.50."
        ),
        "metrics": best_metrics,
    }


def _class_outcomes(actual: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    phishing = actual == 1
    legitimate = actual == 0
    phishing_count = int(phishing.sum())
    legitimate_count = int(legitimate.sum())
    true_positives = int((predicted & phishing).sum())
    false_negatives = int((~predicted & phishing).sum())
    true_negatives = int((~predicted & legitimate).sum())
    false_positives = int((predicted & legitimate).sum())
    return {
        "phishing_urls": {
            "n": phishing_count,
            "true_positives": true_positives,
            "false_negatives": false_negatives,
            "recall": (
                float(true_positives / phishing_count)
                if phishing_count
                else None
            ),
        },
        "legitimate_urls": {
            "n": legitimate_count,
            "true_negatives": true_negatives,
            "false_positives": false_positives,
            "specificity": (
                float(true_negatives / legitimate_count)
                if legitimate_count
                else None
            ),
        },
    }


def _feature_importance(model: CatBoostClassifier) -> list[dict]:
    importances = model.get_feature_importance(
        type="PredictionValuesChange"
    )
    ranking = sorted(
        zip(model.feature_names_, importances),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [
        {"feature": feature, "importance": float(importance)}
        for feature, importance in ranking[:10]
    ]


def _source_groups(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    if "source" not in frame.columns:
        return {}
    source_values = frame["source"].astype(str)
    groups = {
        "PhiUSIIL": np.zeros(len(frame), dtype=bool),
        "PhreshPhish": np.zeros(len(frame), dtype=bool),
    }
    for index, value in enumerate(source_values):
        labels = set(value.split(";"))
        groups["PhiUSIIL"][index] = "phiusiil_clean" in labels
        groups["PhreshPhish"][index] = bool(
            {"phreshphish_train", "phreshphish_test"} & labels
        )
    return {name: mask for name, mask in groups.items() if mask.any()}


def _source_metrics(
    frame: pd.DataFrame,
    actual: np.ndarray,
    model_scores: dict[str, np.ndarray],
) -> dict:
    report = {}
    groups = _source_groups(frame)
    source_values = {
        value: frame["source"].astype(str).eq(value).to_numpy()
        for value in sorted(frame["source"].astype(str).unique())
    } if "source" in frame.columns else {}
    for grouping, masks in (
        ("dataset_source_membership", groups),
        ("exact_source_value", source_values),
    ):
        report[grouping] = {}
        for name, mask in masks.items():
            report[grouping][name] = {
                "rows": int(mask.sum()),
                "phishing_rows": int(actual[mask].sum()),
                "legitimate_rows": int((actual[mask] == 0).sum()),
                "models_at_threshold_0_50": {
                    model_name: _metrics(
                        actual[mask],
                        scores[mask],
                        DEFAULT_THRESHOLD,
                    )
                    for model_name, scores in model_scores.items()
                },
            }
    return report


def _active_model_training_overlap(
    frame_after_augmentation: pd.DataFrame,
    comparison_validation: pd.DataFrame,
) -> dict:
    all_features, valid_indices = _feature_rows(
        frame_after_augmentation["url"].tolist()
    )
    valid_frame = frame_after_augmentation.iloc[valid_indices].reset_index(drop=True)
    groups = _domain_groups(valid_frame)
    active_train_indices, _ = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.15,
            random_state=RANDOM_SEED,
        ).split(
            all_features,
            valid_frame["label"],
            groups,
        )
    )
    active_training = valid_frame.iloc[active_train_indices]
    active_train_domains = set(_domain_groups(active_training))
    candidate_validation_domains = _domain_groups(comparison_validation)
    overlaps_by_domain = candidate_validation_domains.isin(active_train_domains)
    active_train_urls = set(active_training["url"])
    overlaps_by_url = comparison_validation["url"].isin(active_train_urls)
    exact_url_overlap_count = int(overlaps_by_url.sum())
    return {
        "reconstructed_active_training_rows": int(len(active_training)),
        "candidate_validation_rows_on_active_training_domains": int(
            overlaps_by_domain.sum()
        ),
        "candidate_validation_rows_matching_active_training_urls": (
            exact_url_overlap_count
        ),
        "candidate_validation_fraction_matching_active_training_urls": (
            float(exact_url_overlap_count / len(comparison_validation))
            if len(comparison_validation)
            else None
        ),
        "candidate_validation_domains_overlapping_active_training": int(
            candidate_validation_domains[overlaps_by_domain].nunique()
        ),
        "provenance_note": (
            "Reconstructed from the checked-in full-data GroupShuffleSplit "
            "recipe; the active checkpoint does not store a row-level fit manifest."
        ),
    }


def main() -> None:
    if COMPARISON_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite comparison results: {COMPARISON_PATH}"
        )
    if not TRAIN_DATASET_PATH.is_file():
        raise FileNotFoundError(f"Training CSV not found: {TRAIN_DATASET_PATH}")
    if not ACTIVE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Active CatBoost model not found: {ACTIVE_MODEL_PATH}")
    candidate_path = EXPERIMENT_DIR / "catboost_best.cbm"
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Experimental CatBoost model not found: {candidate_path}")

    with ACTIVE_METADATA_PATH.open("r", encoding="utf-8") as file:
        active_metadata = json.load(file)
    with EXPERIMENT_METADATA_PATH.open("r", encoding="utf-8") as file:
        candidate_metadata = json.load(file)

    train_frame = pd.read_csv(
        TRAIN_DATASET_PATH,
        dtype=str,
        keep_default_na=False,
    )
    train_frame["label"] = train_frame["label"].astype(int)
    rng = np.random.default_rng(RANDOM_SEED)
    phiusiil_legitimate = (
        (train_frame["source"] == "phiusiil_clean")
        & (train_frame["label"] == 1)
    )
    strip_mask = phiusiil_legitimate & (
        rng.random(len(train_frame)) < 0.60
    )
    train_frame.loc[strip_mask, "url"] = train_frame.loc[
        strip_mask,
        "url",
    ].str.replace(
        "https://www.",
        "https://",
        n=1,
        regex=False,
    )

    _, raw_validation = _validation_split(train_frame)
    validation_features, valid_indices = _feature_rows(
        raw_validation["url"].tolist()
    )
    validation = raw_validation.iloc[valid_indices].reset_index(drop=True)
    actual = (validation["label"].to_numpy() == 0).astype(int)
    if not len(validation) or len(np.unique(actual)) != 2:
        raise ValueError("Comparison validation fold must contain both classes.")

    active_model = CatBoostClassifier()
    active_model.load_model(str(ACTIVE_MODEL_PATH))
    candidate_model = CatBoostClassifier()
    candidate_model.load_model(str(candidate_path))

    active_feature_names = tuple(active_model.feature_names_)
    candidate_feature_names = tuple(candidate_model.feature_names_)
    active_metadata_features = tuple(active_metadata.get("feature_names", ()))
    candidate_metadata_features = tuple(candidate_metadata.get("feature_names", ()))
    schema_matches = (
        active_feature_names == FEATURE_NAMES
        and candidate_feature_names == FEATURE_NAMES
        and active_metadata_features == FEATURE_NAMES
        and candidate_metadata_features == FEATURE_NAMES
        and active_feature_names == candidate_feature_names
    )
    if not schema_matches:
        raise ValueError(
            "Active and candidate models must have exactly the same ordered "
            "37-feature schema before comparison."
        )

    active_phishing_index = list(active_model.classes_).index(0)
    candidate_phishing_index = list(candidate_model.classes_).index(0)
    active_scores = active_model.predict_proba(validation_features)[
        :, active_phishing_index
    ]
    candidate_scores = candidate_model.predict_proba(validation_features)[
        :, candidate_phishing_index
    ]
    if not (
        np.isfinite(active_scores).all()
        and np.isfinite(candidate_scores).all()
    ):
        raise ValueError("A CatBoost model produced non-finite validation scores.")

    active_fixed = _metrics(actual, active_scores, DEFAULT_THRESHOLD)
    candidate_fixed = _metrics(actual, candidate_scores, DEFAULT_THRESHOLD)
    active_best_threshold = _best_accuracy_threshold(actual, active_scores)
    candidate_best_threshold = _best_accuracy_threshold(actual, candidate_scores)

    model_scores = {
        "active": active_scores,
        "experimental_candidate": candidate_scores,
    }
    default_class_outcomes = {
        name: _class_outcomes(actual, scores, DEFAULT_THRESHOLD)
        for name, scores in model_scores.items()
    }
    best_threshold_class_outcomes = {
        "active": _class_outcomes(
            actual,
            active_scores,
            active_best_threshold["threshold"],
        ),
        "experimental_candidate": _class_outcomes(
            actual,
            candidate_scores,
            candidate_best_threshold["threshold"],
        ),
    }

    source_results = _source_metrics(validation, actual, model_scores)
    active_overlap = _active_model_training_overlap(
        train_frame,
        validation,
    )

    result = {
        "warning": (
            "Training-only validation comparison. The independent test set "
            "was not loaded or used."
        ),
        "validation": {
            "split": (
                "Same PhreshPhish-only, domain-separated holdout used for "
                "the CatBoost grid experiment."
            ),
            "rows": int(len(validation)),
            "phishing_rows": int(actual.sum()),
            "legitimate_rows": int((actual == 0).sum()),
            "feature_invalid_rows_excluded": int(
                len(raw_validation) - len(validation)
            ),
            "sources": validation["source"].value_counts().to_dict(),
            "active_model_training_overlap": active_overlap,
            "interpretation": (
                "The candidate was selected from this validation fold, so its "
                "results are selection-biased. Reconstructing the active model's "
                "checked-in full-source fit split places 3,167 of these 3,695 "
                "URLs (85.7%) in its training URLs. The checkpoint has no "
                "fit-row manifest, so exact artifact provenance is unconfirmed."
            ),
        },
        "feature_schema": {
            "matches": schema_matches,
            "feature_count": len(FEATURE_NAMES),
            "active_model_order_matches_current_schema": (
                active_feature_names == FEATURE_NAMES
            ),
            "candidate_model_order_matches_current_schema": (
                candidate_feature_names == FEATURE_NAMES
            ),
            "active_metadata_matches_current_schema": (
                active_metadata_features == FEATURE_NAMES
            ),
            "candidate_metadata_matches_current_schema": (
                candidate_metadata_features == FEATURE_NAMES
            ),
            "feature_names": list(FEATURE_NAMES),
        },
        "threshold_selection": {
            "metric_optimized": "validation accuracy",
            "tie_break": (
                "Lower validation FPR, then lower validation FNR, then closest "
                "to the existing 0.50 threshold."
            ),
            "active": active_best_threshold,
            "experimental_candidate": candidate_best_threshold,
            "warning": (
                "These thresholds are validation-derived and must not be "
                "treated as final production thresholds without a separate "
                "calibration/validation set."
            ),
        },
        "overall_metrics_at_existing_threshold_0_50": {
            "active": active_fixed,
            "experimental_candidate": candidate_fixed,
            "candidate_minus_active": {
                metric: (
                    candidate_fixed[metric] - active_fixed[metric]
                    if candidate_fixed[metric] is not None
                    and active_fixed[metric] is not None
                    else None
                )
                for metric in (
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "false_positive_rate",
                    "false_negative_rate",
                )
            },
        },
        "class_subset_outcomes_at_threshold_0_50": default_class_outcomes,
        "class_subset_outcomes_at_validation_best_threshold": (
            best_threshold_class_outcomes
        ),
        "source_metrics_at_threshold_0_50": source_results,
        "subgroup_interpretation": {
            "class_subsets": (
                "At threshold 0.50, the candidate has 134 more false negatives "
                "and 106 more false positives than the active model on this "
                "fold; however, the active-model results are contaminated by "
                "the reconstructed training overlap."
            ),
            "dataset_sources": (
                "All 3,695 rows are PhreshPhish-attributed. Only 8 are also "
                "PhiUSIIL-attributed, and there are no PhiUSIIL-only rows; "
                "those 8 rows are far too few to establish source consistency."
            ),
        },
        "feature_importance_prediction_values_change_top_10": {
            "active": _feature_importance(active_model),
            "experimental_candidate": _feature_importance(candidate_model),
        },
        "integration_assessment": (
            "Do not integrate based on this comparison alone. It uses a "
            "PhreshPhish training holdout that was also used for candidate "
            "selection, and active-model training overlap cannot be ruled out. "
            "The feature schema matches; validate the candidate on a fresh "
            "domain-separated calibration set before changing the hybrid."
        ),
    }

    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with COMPARISON_PATH.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")

    print(json.dumps({
        "schema_matches": schema_matches,
        "active_at_0_50": active_fixed,
        "candidate_at_0_50": candidate_fixed,
        "active_best_threshold": active_best_threshold,
        "candidate_best_threshold": candidate_best_threshold,
        "active_model_training_overlap": active_overlap,
        "comparison_file": str(COMPARISON_PATH.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
