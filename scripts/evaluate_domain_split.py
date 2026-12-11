
import os
import sys
import pandas as pd
import numpy as np

from urllib.parse import urlparse
from catboost import CatBoostClassifier

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Locate project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backend.qr_analysis.url_features import extract_url_features

DATASET_PATH = os.path.join(ROOT, "datasets", "urls", "phiusiil.csv")
MODEL_DIR = os.path.join(ROOT, "models")


def get_domain(url):
    """Extract a normalized hostname for domain-based splitting."""
    url = str(url).strip()

    if "://" not in url:
        url = "//" + url

    domain = urlparse(url).hostname

    if not domain:
        return None

    domain = domain.lower().strip(".")

    if domain.startswith("www."):
        domain = domain[4:]

    return domain


def main():

    print("Loading PhiUSIIL dataset...")

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label"]).copy()

    # Extract domains for grouping
    df["group_domain"] = df["URL"].apply(get_domain)

    df = df.dropna(subset=["group_domain"]).copy()

    print("Total usable records:", len(df))
    print("Unique domains:", df["group_domain"].nunique())

    # Extract the same features used during QR analysis
    print("\nExtracting URL features...")

    X = pd.DataFrame(
        [
            extract_url_features(url)
            for url in df["URL"].astype(str)
        ]
    )

    y = df["label"].astype(int)
    groups = df["group_domain"]

    # First split: 80% training pool, 20% final test
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_pool_idx, test_idx = next(
        first_split.split(X, y, groups)
    )

    # Second split: separate validation domains
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.1875,
        random_state=43
    )

    train_relative_idx, val_relative_idx = next(
        second_split.split(
            X.iloc[train_pool_idx],
            y.iloc[train_pool_idx],
            groups.iloc[train_pool_idx]
        )
    )

    train_idx = train_pool_idx[train_relative_idx]
    val_idx = train_pool_idx[val_relative_idx]

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]

    train_domains = set(groups.iloc[train_idx])
    val_domains = set(groups.iloc[val_idx])
    test_domains = set(groups.iloc[test_idx])

    print("\n========== SPLIT INFORMATION ==========")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    print("Training domains:", len(train_domains))
    print("Validation domains:", len(val_domains))
    print("Testing domains:", len(test_domains))

    # Verify no domain overlap
    assert train_domains.isdisjoint(val_domains)
    assert train_domains.isdisjoint(test_domains)
    assert val_domains.isdisjoint(test_domains)

    print("\nDomain overlap check: PASSED")

    # Verify that every split contains both classes
    for name, labels in [
        ("Training", y_train),
        ("Validation", y_val),
        ("Testing", y_test)
    ]:
        print(f"{name} label counts:")
        print(labels.value_counts().sort_index())

        if labels.nunique() != 2:
            raise ValueError(
                f"{name} split does not contain both classes. "
                "A different group split is required."
            )

    # Train CatBoost
    print("\nStarting domain-separated CatBoost training...")

    model = CatBoostClassifier(
        iterations=800,
        depth=8,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=100,
        allow_writing_files=False,
        thread_count=-1
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=80,
        use_best_model=True
    )

    # Evaluate only on unseen test domains
    predictions = model.predict(X_test).astype(int).ravel()
    probabilities = model.predict_proba(X_test)

    accuracy = accuracy_score(y_test, predictions)

    phishing_column = list(model.classes_).index(0)
    phishing_probabilities = probabilities[:, phishing_column]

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
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )
    )

    # Save as a separate model; preserve original model
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(
        MODEL_DIR,
        "url_catboost_domain_split.cbm"
    )

    model.save_model(model_path)

    print("\nDomain-separated model saved:", model_path)
    print("Evaluation completed!")


if __name__ == "__main__":
    main()
