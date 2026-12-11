
import pandas as pd
import numpy as np

from backend.qr_analysis.url_features import extract_url_features

DATASET = "datasets/urls/phiusiil.csv"
TARGET = "https://archive.org/"
df = pd.read_csv(DATASET)

print("Searching for exact URL...")

normalized = (
    df["URL"].astype(str)
    .str.strip()
    .str.rstrip("/")
    .str.lower()
)

target_normalized = TARGET.rstrip("/").lower()

exact = df[normalized == target_normalized]

print("\nExact URL matches:", len(exact))

if len(exact):
    print(exact[["URL", "label"]].to_string(index=False))
else:
    print("URL not found exactly in dataset.")

print("\nExtracting target features...")

target_features = extract_url_features(TARGET)

print(target_features)

print("\nExtracting dataset features...")

features = pd.DataFrame([
    extract_url_features(url)
    for url in df["URL"].astype(str)
])

# Find URLs with exactly the same feature vector
target_series = pd.Series(target_features)

matches = features.eq(target_series).all(axis=1)

matching_rows = df.loc[matches]

print("\nExact feature-vector matches:", len(matching_rows))

if len(matching_rows):

    print("\nLabel distribution:")
    print(matching_rows["label"].value_counts())

    print("\nLabel percentages:")
    print(
        matching_rows["label"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nMatching URL samples:")
    print(
        matching_rows[["URL", "label"]]
        .head(20)
        .to_string(index=False)
    )

# Show the most similar rows based on categorical and numeric feature differences
differences = (
    features != target_series
).sum(axis=1)

nearest_indices = np.argsort(differences.to_numpy())[:15]

print("\n15 closest feature patterns:")

print(
    df.iloc[nearest_indices][["URL", "label"]]
    .assign(
        differing_features=differences.iloc[nearest_indices].to_numpy()
    )
    .to_string(index=False)
)
