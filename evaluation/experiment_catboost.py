"""Compare CatBoost source-weighting and hyperparameter candidates on validation only."""

import gc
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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.qr_analysis.url_features_v2 import FEATURE_NAMES
from evaluation.train_candidate import (
    TRAIN_DATASET_PATH,
    _catboost_sample_weights,
    _feature_rows,
    _validation_split,
)


OUTPUT_DIR = ROOT / "models" / "experiments" / "catboost_grid_v1"
RESULTS_PATH = ROOT / "evaluation" / "catboost_grid_validation.json"
RANDOM_SEED = 42
ITERATIONS = 1000
EARLY_STOPPING_ROUNDS = 80
PHISHING_THRESHOLD = 0.50
DEPTHS = (6, 8, 10)
LEARNING_RATES = (0.02, 0.03, 0.05)


def _metrics(actual_phishing: np.ndarray, phishing_scores: np.ndarray) -> dict:
    predicted = (phishing_scores >= PHISHING_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        actual_phishing,
        predicted,
        labels=[0, 1],
    ).ravel()
    return {
        "n": int(len(actual_phishing)),
        "accuracy": float(accuracy_score(actual_phishing, predicted)),
        "precision": float(
            precision_score(actual_phishing, predicted, zero_division=0)
        ),
        "recall": float(recall_score(actual_phishing, predicted, zero_division=0)),
        "f1": float(f1_score(actual_phishing, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual_phishing, phishing_scores)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
        "confusion_matrix_actual_legitimate_phishing": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
    }


def _load_validation_data():
    frame = pd.read_csv(
        TRAIN_DATASET_PATH,
        dtype=str,
        keep_default_na=False,
    )
    frame["label"] = frame["label"].astype(int)
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Training labels must use 0=Phishing and 1=Legitimate.")

    rng = np.random.default_rng(RANDOM_SEED)
    phiusiil_legitimate = (
        (frame["source"] == "phiusiil_clean") & (frame["label"] == 1)
    )
    strip_mask = phiusiil_legitimate & (rng.random(len(frame)) < 0.60)
    frame.loc[strip_mask, "url"] = frame.loc[strip_mask, "url"].str.replace(
        "https://www.",
        "https://",
        n=1,
        regex=False,
    )

    training, validation = _validation_split(frame)
    train_features, train_indices = _feature_rows(training["url"].tolist())
    validation_features, validation_indices = _feature_rows(
        validation["url"].tolist()
    )
    if not train_indices or not validation_indices:
        raise ValueError("CatBoost requires feature-valid train and validation rows.")

    train_frame = training.iloc[train_indices].reset_index(drop=True)
    validation_frame = validation.iloc[validation_indices].reset_index(drop=True)
    validation_target = (validation_frame["label"].to_numpy() == 0).astype(int)
    if len(np.unique(validation_target)) != 2:
        raise ValueError("The domain-separated validation fold needs both labels.")
    return train_features, train_frame, validation_features, validation_frame, validation_target


def _fit_candidate(
    train_features: pd.DataFrame,
    train_frame: pd.DataFrame,
    validation_features: pd.DataFrame,
    validation_frame: pd.DataFrame,
    source_weighting: str,
    depth: int,
    learning_rate: float,
) -> tuple[CatBoostClassifier, dict]:
    if source_weighting == "current":
        sample_weights = _catboost_sample_weights(train_frame)
    elif source_weighting == "uniform":
        sample_weights = None
    else:
        raise ValueError(f"Unknown source-weighting option: {source_weighting}")

    model = CatBoostClassifier(
        iterations=ITERATIONS,
        depth=depth,
        learning_rate=learning_rate,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    model.fit(
        train_features,
        train_frame["label"].to_numpy(),
        sample_weight=sample_weights,
        eval_set=(
            validation_features,
            validation_frame["label"].to_numpy(),
        ),
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        use_best_model=True,
        verbose=False,
    )
    phishing_index = list(model.classes_).index(0)
    scores = model.predict_proba(validation_features)[:, phishing_index]
    metrics = _metrics(
        (validation_frame["label"].to_numpy() == 0).astype(int),
        scores,
    )
    metrics.update(
        {
            "source_weighting": source_weighting,
            "depth": depth,
            "learning_rate": learning_rate,
            "best_iteration": int(model.get_best_iteration()),
        }
    )
    return model, metrics


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite experiment directory: {OUTPUT_DIR}")
    if RESULTS_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite experiment results: {RESULTS_PATH}")

    (
        train_features,
        train_frame,
        validation_features,
        validation_frame,
        validation_target,
    ) = _load_validation_data()

    model_specs = [
        (source_weighting, depth, learning_rate)
        for source_weighting in ("current", "uniform")
        for depth in DEPTHS
        for learning_rate in LEARNING_RATES
    ]
    results = []
    model_by_spec = {}

    print(
        "CatBoost grid: 2 source-weighting options x "
        f"{len(DEPTHS)} depths x {len(LEARNING_RATES)} learning rates."
    )
    print(
        f"Training rows={len(train_frame)}, validation rows={len(validation_frame)} "
        f"(PhreshPhish train holdout; domain-disjoint)."
    )

    for index, (source_weighting, depth, learning_rate) in enumerate(
        model_specs,
        start=1,
    ):
        model, metrics = _fit_candidate(
            train_features,
            train_frame,
            validation_features,
            validation_frame,
            source_weighting,
            depth,
            learning_rate,
        )
        results.append(metrics)
        model_by_spec[(source_weighting, depth, learning_rate)] = model
        print(
            f"[{index}/{len(model_specs)}] weights={source_weighting}, "
            f"depth={depth}, lr={learning_rate:.2f}, "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"FNR={metrics['false_negative_rate']:.4f}, "
            f"FPR={metrics['false_positive_rate']:.4f}, "
            f"AUC={metrics['roc_auc']:.4f}"
        )

    baseline_spec = ("current", 8, 0.05)
    baseline = next(
        result
        for result in results
        if (
            result["source_weighting"],
            result["depth"],
            result["learning_rate"],
        )
        == baseline_spec
    )

    eligible = [
        result
        for result in results
        if result["false_positive_rate"] <= baseline["false_positive_rate"]
    ]
    best = max(
        eligible,
        key=lambda result: (
            result["accuracy"],
            -result["false_negative_rate"],
            result["roc_auc"],
        ),
    )
    best_spec = (
        best["source_weighting"],
        best["depth"],
        best["learning_rate"],
    )
    best_model = model_by_spec[best_spec]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    model_path = OUTPUT_DIR / "catboost_best.cbm"
    best_model.save_model(str(model_path))
    metadata = {
        "model_file": model_path.name,
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "csv_label_mapping": {"0": "Phishing", "1": "Legitimate"},
        "evaluation_target": {"0": "Legitimate", "1": "Phishing"},
        "threshold": PHISHING_THRESHOLD,
        "selection_rule": (
            "Among grid candidates with validation FPR no higher than the "
            "current-weighting depth-8, learning-rate-0.05 baseline, select "
            "highest validation accuracy; ties prefer lower FNR, then higher AUC."
        ),
        "false_positive_rate_ceiling": baseline["false_positive_rate"],
        "selected_candidate": best,
    }
    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    result_document = {
        "warning": (
            "Training-only, domain-separated validation results. The independent "
            "test set was not loaded or used for model selection."
        ),
        "validation": {
            "source": "PhreshPhish training partition only",
            "training_rows": int(len(train_frame)),
            "rows": int(len(validation_frame)),
            "phishing_rows": int(validation_target.sum()),
            "legitimate_rows": int((validation_target == 0).sum()),
            "source_values": validation_frame["source"].value_counts().to_dict(),
            "feature_count": len(FEATURE_NAMES),
        },
        "experiment": {
            "weighting_options": {
                "current": {
                    "phiusiil_phishing": 0.25,
                    "phiusiil_legitimate": 0.20,
                    "phreshphish_phishing": 3.0,
                    "phreshphish_legitimate": 4.0,
                },
                "uniform": (
                    "No per-row source sample weights; CatBoost's existing "
                    "auto_class_weights='Balanced' remains enabled."
                ),
            },
            "depths": list(DEPTHS),
            "learning_rates": list(LEARNING_RATES),
            "iterations": ITERATIONS,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "feature_schema_unchanged": True,
            "test_set_used": False,
        },
        "baseline": baseline,
        "selected_candidate": best,
        "all_candidates": results,
        "saved_model": str(model_path.relative_to(ROOT)),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("x", encoding="utf-8") as file:
        json.dump(result_document, file, indent=2, allow_nan=False)
        file.write("\n")

    print("\nSelected candidate:", json.dumps(best, indent=2))
    print("Current-recipe baseline:", json.dumps(baseline, indent=2))
    print(f"Saved separate experiment model: {model_path.relative_to(ROOT)}")
    print(f"Saved validation grid results: {RESULTS_PATH.relative_to(ROOT)}")
    print(
        "Independent test data and deployed CatBoost/model files were not "
        "loaded, modified, or used."
    )
    model_by_spec.clear()
    gc.collect()


if __name__ == "__main__":
    main()
