
import pandas as pd
import shap
import numpy as np

from catboost import CatBoostClassifier
from backend.qr_analysis.url_features import extract_url_features

model = CatBoostClassifier()
model.load_model("models/url_catboost_domain_split.cbm")

urls = [
    "https://www.motley.ie",
    "https://www.thegreatcourses.com/"
]

explainer = shap.TreeExplainer(model)

for url in urls:

    X = pd.DataFrame([extract_url_features(url)])

    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        values = np.asarray(shap_values[1]).reshape(-1)
    else:
        values = np.asarray(shap_values).reshape(-1)

    base = np.asarray(explainer.expected_value).reshape(-1)

    if len(base) > 1:
        base_value = float(base[1])
    else:
        base_value = float(base[0])

    raw_score = float(
        model.predict(X, prediction_type="RawFormulaVal")[0]
    )

    print("\n" + "=" * 65)
    print("URL:", url)
    print("Raw score (Legitimate class):", raw_score)
    print("SHAP base value:", base_value)
    print("SHAP sum:", base_value + values.sum())

    # Positive contributions favor Legitimate.
    # Negative contributions favor Phishing.
    explanation = pd.DataFrame({
        "Feature": X.columns,
        "Value": X.iloc[0].values,
        "SHAP_Legitimate": values
    })

    explanation["Direction"] = np.where(
        explanation["SHAP_Legitimate"] >= 0,
        "Favors Legitimate",
        "Favors Phishing"
    )

    explanation["Absolute_Impact"] = (
        explanation["SHAP_Legitimate"].abs()
    )

    print(
        explanation.sort_values(
            "Absolute_Impact",
            ascending=False
        ).to_string(index=False)
    )
