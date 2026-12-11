
import os
import json
import pandas as pd
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    ROOT, "models", "url_catboost_domain_split.cbm"
)

FEATURE_PATH = os.path.join(
    ROOT, "models", "url_feature_names.json"
)

model = CatBoostClassifier()
model.load_model(MODEL_PATH)

with open(FEATURE_PATH, "r") as file:
    feature_names = json.load(file)

importance = model.get_feature_importance()

results = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

results = results.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== CATBOOST FEATURE IMPORTANCE ==========")
print(results.to_string(index=False))

os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)

results.to_csv(
    os.path.join(ROOT, "docs", "catboost_feature_importance.csv"),
    index=False
)

plt.figure(figsize=(10, 7))
plt.barh(results["Feature"], results["Importance"])
plt.gca().invert_yaxis()
plt.xlabel("Feature Importance")
plt.title("CatBoost URL Classification - Feature Importance")
plt.tight_layout()

plt.savefig(
    os.path.join(ROOT, "docs", "catboost_feature_importance.png"),
    dpi=300
)

print("\nFeature importance saved in docs/")
