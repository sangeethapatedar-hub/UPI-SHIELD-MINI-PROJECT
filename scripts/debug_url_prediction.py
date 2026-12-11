
import pandas as pd
from catboost import CatBoostClassifier

from backend.qr_analysis.url_features import extract_url_features

model = CatBoostClassifier()
model.load_model("models/url_catboost_domain_split.cbm")

urls = [
    "https://www.motley.ie",
    "https://www.thegreatcourses.com/"
]

print("MODEL FEATURE ORDER:")
print(model.feature_names_)

for url in urls:

    features = extract_url_features(url)
    X = pd.DataFrame([features])

    print("\n" + "=" * 55)
    print("URL:", url)

    print("\nFEATURE VALUES:")
    print(X.to_string(index=False))

    print("\nFEATURE ORDER MATCH:")
    print(list(X.columns) == model.feature_names_)

    probabilities = model.predict_proba(X)[0]

    print("\nCLASS LABELS:", model.classes_)
    print("PROBABILITIES:", probabilities)

    print("PHISHING PROBABILITY:",
          probabilities[list(model.classes_).index(0)] * 100)

    raw_score = model.predict(
        X,
        prediction_type="RawFormulaVal"
    )

    print("RAW FORMULA SCORE:", raw_score)
