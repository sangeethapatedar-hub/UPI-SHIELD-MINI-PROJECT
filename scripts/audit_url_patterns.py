
import pandas as pd

from backend.qr_analysis.url_features import extract_url_features

DATASET = "datasets/urls/phiusiil.csv"

df = pd.read_csv(DATASET)

urls = [
    "https://www.thegreatcourses.com/",
    "https://www.motley.ie"
]

for url in urls:

    print("\n" + "=" * 65)
    print("AUDITING:", url)

    target_features = extract_url_features(url)

    features = pd.DataFrame([
        extract_url_features(u)
        for u in df["URL"].astype(str)
    ])

    # Check exact matches across all extracted features
    exact_match = features.eq(
        pd.Series(target_features)
    ).all(axis=1)

    matching = df.loc[exact_match]

    print("\nExact feature-pattern matches:", len(matching))

    if len(matching):

        print("\nLabel distribution:")
        print(matching["label"].value_counts())

        print("\nPhishing / legitimate proportions:")
        print(
            matching["label"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

        print("\nSample matching URLs:")
        print(
            matching[["URL", "label"]]
            .head(15)
            .to_string(index=False)
        )

    # Examine the two dominant features
    partial_match = (
        (features["path_length"] == target_features["path_length"]) &
        (features["num_slashes"] == target_features["num_slashes"])
    )

    partial = df.loc[partial_match]

    print("\nMatches on path_length and num_slashes:", len(partial))

    if len(partial):

        print("\nPartial-match label distribution:")
        print(partial["label"].value_counts())

        print("\nSample partial matches:")
        print(
            partial[["URL", "label"]]
            .head(15)
            .to_string(index=False)
        )
