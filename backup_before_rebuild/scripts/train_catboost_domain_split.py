
import os
import sys
import json
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit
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
MODEL_DIR = os.path.join(ROOT, "models")

RANDOM_STATE = 42


def extract_domain(url):
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(str(url).strip())
        return (parsed.hostname or "").lower()
    except ValueError:
        return ""


def main():

    print("Loading PhiUSIIL dataset...")

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label"]).copy()

    df["domain"] = df["URL"].apply(extract_domain)
    df = df[df["domain"] != ""].copy()

    print("Total records:", len(df))
    print("Unique domains:", df["domain"].nunique())

    print("\nExtracting URL features...")

    X = pd.DataFrame([
        extract_url_features(url)
        for url in df["URL"].astype(str)
    ])

    y = df["label"].astype(int)
    groups = df["domain"]

    print("Feature count:", X.shape[1])
    print("Feature names:", list(X.columns))

    # First split: 80% training, 20% temporary
    split1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_idx, temp_idx = next(
        split1.split(X, y, groups)
    )

    # Second split: temporary into validation and test
    X_temp = X.iloc[temp_idx]
    y_temp = y.iloc[temp_idx]
    groups_temp = groups.iloc[temp_idx]

    split2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=RANDOM_STATE
    )

    val_relative, test_relative = next(
        split2.split(X_temp, y_temp, groups_temp)
    )

    val_idx = temp_idx[val_relative]
    test_idx = temp_idx[test_relative]

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]

    train_domains = set(groups.iloc[train_idx])
    val_domains = set(groups.iloc[val_idx])
    test_domains = set(groups.iloc[test_idx])

    assert train_domains.isdisjoint(val_domains)
    assert train_domains.isdisjoint(test_domains)
    assert val_domains.isdisjoint(test_domains)

    print("\n========== DATA SPLIT ==========")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    print("Training domains:", len(train_domains))
    print("Validation domains:", len(val_domains))
    print("Testing domains:", len(test_domains))

    print("\nTraining label counts:")
    print(y_train.value_counts().sort_index())

    print("\nValidation label counts:")
    print(y_val.value_counts().sort_index())

    print("\nTesting label counts:")
    print(y_test.value_counts().sort_index())

    # CatBoost model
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
        thread_count=-1
    )

    print("\nStarting domain-separated CatBoost training...")

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=100,
        use_best_model=True
    )

    # Evaluate only on untouched test data
    predictions = model.predict(X_test).astype(int).ravel()
    probabilities = model.predict_proba(X_test)

    phishing_index = list(model.classes_).index(0)
    phishing_probabilities = probabilities[:, phishing_index]

    accuracy = accuracy_score(y_test, predictions)

    phishing_auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_probabilities
    )

    print("\n========== DOMAIN TEST RESULTS ==========")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Phishing ROC-AUC:", round(phishing_auc, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    # Save as a new model; do not overwrite existing model
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(
        MODEL_DIR,
        "url_catboost_domain_split_new.cbm"
    )

    model.save_model(model_path)

    feature_path = os.path.join(
        MODEL_DIR,
        "url_catboost_domain_split_new_features.json"
    )

    with open(feature_path, "w", encoding="utf-8") as file:
        json.dump(list(X.columns), file, indent=4)

    print("\nNew model saved:", model_path)
    print("Feature names saved:", feature_path)
    print("Domain separation verified.")


if __name__ == "__main__":
    main()
