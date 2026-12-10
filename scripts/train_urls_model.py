
import pandas as pd
import numpy as np
import re
import os
import joblib

from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("datasets/phiusiil.csv")

# 2. Extract URL-based features
def extract_features(url):
    parsed = urlparse(str(url))
    domain = parsed.netloc
    path = parsed.path

    return {
        "url_length": len(url),
        "domain_length": len(domain),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_question_marks": url.count("?"),
        "num_equal": url.count("="),
        "num_at": url.count("@"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_subdomains": max(domain.count(".") - 1, 0),
        "has_https": int(parsed.scheme == "https"),
        "has_ip": int(bool(re.match(
            r"^(?:\d{1,3}\.){3}\d{1,3}$",
            domain.split(":")[0]
        ))),
        "has_obfuscation": int("%" in url or "@" in url),
        "has_suspicious_word": int(
            any(word in url.lower() for word in
                ["login", "verify", "bank", "secure",
                 "update", "signin", "account"])
        )
    }


# 3. Generate feature dataframe
X = pd.DataFrame(
    df["URL"].apply(extract_features).tolist()
)

y = df["label"]

print("Features:", X.shape)
print("Labels:", y.value_counts())

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Train Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("\nTraining model...")
model.fit(X_train, y_train)

# 6. Evaluate
predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Phishing", "Legitimate"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 7. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/url_phishing_model.pkl")
joblib.dump(list(X.columns), "models/url_features.pkl")

print("\nModel saved successfully!")
