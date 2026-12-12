
import pandas as pd
import numpy as np

from backend.qr_analysis.url_features import extract_url_features

DATASET = "datasets/urls/phiusiil.csv"

TARGETS = [
    "https://www.google.com/",
    "https://www.wikipedia.org/",
    "https://www.microsoft.com/",
    "https://archive.org/"
]

df = pd.read_csv(DATASET)

df = df.sample(
    n=min(30000, len(df)),
    random_state=42
).reset_index(drop=True)

print("Dataset loaded:", len(df), "records")

print("\nExtracting dataset features...")

features = pd.DataFrame([
    extract_url_features(url)
    for url in df["URL"].astype(str)
])

for target in TARGETS:

    print("\n" + "=" * 60)
    print("TARGET:", target)
    print("=" * 60)

    target_features = pd.Series(
        extract_url_features(target)
    )

    differences = (
        features != target_features
    ).sum(axis=1)

    exact_matches = df.loc[differences == 0]

    print("Exact feature matches:", len(exact_matches))

    if len(exact_matches):
        print("\nMatching label distribution:")
        print(exact_matches["label"].value_counts())

    nearest_indices = np.argsort(
        differences.to_numpy()
    )[:10]

    nearest = df.iloc[nearest_indices][
        ["URL", "label"]
    ].copy()

    nearest["differing_features"] = (
        differences.iloc[nearest_indices].to_numpy()
    )

    print("\n10 closest dataset URLs:")
    print(nearest.to_string(index=False))
