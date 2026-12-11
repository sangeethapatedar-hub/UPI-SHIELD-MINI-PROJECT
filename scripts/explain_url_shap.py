
import os
import sys
import json
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    ROOT, "models", "url_catboost_domain_split.cbm"
)

FEATURE_PATH = os.path.join(
    ROOT, "models", "url_feature_names.json"
)

OUTPUT_DIR = os.path.join(ROOT, "docs", "shap_results")

sys.path.insert(0, ROOT)

from backend.qr_analysis.url_features import extract_url_features


def load_model():

    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)

    with open(FEATURE_PATH, "r") as file:
        feature_names = json.load(file)

    return model, feature_names


def explain_url(url, model, feature_names, explainer):

    # Extract features using the same function used during training
    features = extract_url_features(url)

    X = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    # Predict
    prediction = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]

    phishing_index = list(model.classes_).index(0)
    phishing_probability = float(probabilities[phishing_index])

    # Calculate SHAP values
    shap_values = explainer(X)

    # Select the explanation for the phishing class
    class_index = list(model.classes_).index(0)

    values = shap_values.values

    if values.ndim == 3:
        phishing_shap = values[0, :, class_index]
        base_value = shap_values.base_values[0, class_index]
    else:
        phishing_shap = values[0]
        base_value = np.asarray(
            shap_values.base_values
        ).reshape(-1)[0]

    explanation = pd.DataFrame({
        "Feature": feature_names,
        "Value": X.iloc[0].values,
        "SHAP Contribution": phishing_shap
    })

    explanation["Absolute Contribution"] = (
        explanation["SHAP Contribution"].abs()
    )

    explanation = explanation.sort_values(
        by="Absolute Contribution",
        ascending=False
    )

    print("\n========== URL ANALYSIS ==========")
    print("URL:", url)

    print(
        "Prediction:",
        "PHISHING" if prediction == 0 else "LEGITIMATE"
    )

    print(
        "Phishing probability:",
        round(phishing_probability * 100, 2), "%"
    )

    print("\nTop contributing features:")
    print(explanation.head(10).to_string(index=False))

    print("\nSHAP base value for phishing output:", base_value)

    # Save individual explanation
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    filename = "individual_shap_explanation.csv"

    explanation.to_csv(
        os.path.join(OUTPUT_DIR, filename),
        index=False
    )

    return X, explanation


def main():

    print("Loading CatBoost model...")

    model, feature_names = load_model()

    # Use a sample of dataset URLs for a global SHAP summary
    dataset_path = os.path.join(
        ROOT, "datasets", "urls", "phiusiil.csv"
    )

    df = pd.read_csv(dataset_path)

    sample = df.sample(
        n=min(500, len(df)),
        random_state=42
    )

    X_sample = pd.DataFrame([
        extract_url_features(url)
        for url in sample["URL"].astype(str)
    ])[feature_names]

    print("Creating SHAP explainer...")

    explainer = shap.TreeExplainer(model)

    print("Calculating SHAP values...")

    shap_values = explainer(X_sample)

    # Extract phishing-class SHAP values
    class_index = list(model.classes_).index(0)

    if shap_values.values.ndim == 3:
        phishing_values = shap_values.values[:, :, class_index]
    else:
        phishing_values = shap_values.values

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Global feature importance
    mean_importance = np.abs(phishing_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean Absolute SHAP": mean_importance
    }).sort_values(
        by="Mean Absolute SHAP",
        ascending=False
    )

    importance_df.to_csv(
        os.path.join(OUTPUT_DIR, "global_shap_importance.csv"),
        index=False
    )

    print("\n========== GLOBAL SHAP IMPORTANCE ==========")
    print(importance_df.to_string(index=False))

    # Global summary plot
    shap.summary_plot(
        phishing_values,
        X_sample,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "shap_summary.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Explain one example URL
    test_url = input(
        "\nEnter a URL to explain (or press Enter for sample): "
    ).strip()

    if not test_url:
        test_url = "http://example-login-verify.com"

    explain_url(
        test_url,
        model,
        feature_names,
        explainer
    )

    print("\nSHAP files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
