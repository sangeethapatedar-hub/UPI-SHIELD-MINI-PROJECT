
import os
import sys
import pandas as pd

from urllib.parse import urlparse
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


def get_domain(url):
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

    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label"]).copy()

    df["group_domain"] = df["URL"].apply(get_domain)
    df = df.dropna(subset=["group_domain"]).copy()

    print("Extracting features...")

    X = pd.DataFrame([
        extract_url_features(url)
        for url in df["URL"].astype(str)
    ])

    y = df["label"].astype(int)
    groups = df["group_domain"]

    # Remove the dominant HTTPS feature
    X = X.drop(columns=["has_https"])

    print("Features after removing HTTPS:", list(X.columns))

    # Separate domains into training and test sets
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Train model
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

    print("\nTraining CatBoost without HTTPS...")

    model.fit(
        X_train,
        y_train,
        eval_set=(X_test, y_test),
        early_stopping_rounds=80,
        use_best_model=True
    )

    predictions = model.predict(X_test).astype(int).ravel()
    probabilities = model.predict_proba(X_test)

    phishing_column = list(model.classes_).index(0)
    phishing_probabilities = probabilities[:, phishing_column]

    accuracy = accuracy_score(y_test, predictions)

    auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_probabilities
    )

    print("\n========== WITHOUT HTTPS RESULTS ==========")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Phishing ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)

    model.save_model(
        os.path.join(ROOT, "models", "url_catboost_no_https.cbm")
    )

    print("\nModel saved successfully.")


if __name__ == "__main__":
    main()
