
import os
import sys
import json
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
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


def main():

    print("Loading PhiUSIIL dataset...")

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label"])

    print("Total records:", len(df))

    # Extract the same features used by the QR analysis module
    print("\nExtracting URL features...")

    X = pd.DataFrame(
        [
            extract_url_features(url)
            for url in df["URL"].astype(str)
        ]
    )

    y = df["label"].astype(int)

    print("Features:", list(X.columns))
    print("Feature matrix:", X.shape)

    # 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # CatBoost classifier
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

    print("\nStarting CatBoost training...")

    model.fit(
        X_train,
        y_train,
        eval_set=(X_test, y_test),
        early_stopping_rounds=80,
        use_best_model=True
    )

    # Predictions
    predictions = model.predict(X_test).astype(int).ravel()
    probabilities = model.predict_proba(X_test)

    # Label 0 means phishing
    phishing_column = list(model.classes_).index(0)
    phishing_probabilities = probabilities[:, phishing_column]

    accuracy = accuracy_score(y_test, predictions)
    phishing_auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_probabilities
    )

    print("\n========== CATBOOST RESULTS ==========")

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

    # Save model and feature information
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "url_catboost.cbm")
    model.save_model(model_path)

    feature_path = os.path.join(MODEL_DIR, "url_feature_names.json")

    with open(feature_path, "w") as file:
        json.dump(list(X.columns), file, indent=4)

    print("\nModel saved:", model_path)
    print("Feature names saved:", feature_path)
    print("\nCatBoost training completed!")


if __name__ == "__main__":
    main()
