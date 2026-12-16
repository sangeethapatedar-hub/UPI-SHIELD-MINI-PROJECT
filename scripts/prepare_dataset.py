
import json
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "datasets" / "urls" / "phiusiil.csv"
OUTPUT_FILE = ROOT / "datasets" / "urls" / "phiusiil_clean.csv"
REPORT_FILE = ROOT / "datasets" / "urls" / "dataset_report.json"


def get_hostname(url):
    try:
        parsed = urlsplit(url)
        return (parsed.hostname or "").lower()
    except ValueError:
        return ""


def validate_url(url):
    try:
        parsed = urlsplit(url)

        return (
            parsed.scheme.lower() in ("http", "https")
            and bool(parsed.hostname)
            and " " not in url
        )
    except ValueError:
        return False


def main():

    print("Loading original PhiUSIIL dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print("Original records:", len(df))

    required_columns = {"URL", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset must contain URL and label columns."
        )

    # Keep only required fields
    df = df[["URL", "label"]].copy()

    # Remove missing values
    df = df.dropna(subset=["URL", "label"])

    # Normalize URL text
    df["URL"] = df["URL"].astype(str).str.strip()

    # Convert labels to integers
    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # Keep only known labels
    df = df[df["label"].isin([0, 1])]

    # Remove invalid URLs
    df["valid_url"] = df["URL"].apply(validate_url)

    invalid_count = int((~df["valid_url"]).sum())

    df = df[df["valid_url"]].copy()
    df.drop(columns=["valid_url"], inplace=True)

    # Remove duplicate URLs
    before_duplicates = len(df)

    df.drop_duplicates(
        subset=["URL"],
        keep="first",
        inplace=True
    )

    duplicate_count = before_duplicates - len(df)

    # Extract hostname for future domain-separated splitting
    df["domain"] = df["URL"].apply(get_hostname)

    df = df[df["domain"] != ""].copy()

    # Dataset statistics
    label_counts = {
        str(label): int(count)
        for label, count in df["label"].value_counts().items()
    }

    domain_counts = {
        str(label): int(
            df[df["label"] == label]["domain"].nunique()
        )
        for label in [0, 1]
    }

    https_distribution = {
        str(label): {
            str(value): int(count)
            for value, count in (
                df[df["label"] == label]["URL"]
                .str.lower()
                .str.startswith("https://")
                .value_counts()
                .items()
            )
        }
        for label in [0, 1]
    }

    path_distribution = {}

    for label in [0, 1]:
        subset = df[df["label"] == label]

        has_path = subset["URL"].apply(
            lambda url: bool(urlsplit(url).path.strip("/"))
        )

        path_distribution[str(label)] = {
            "with_path": int(has_path.sum()),
            "without_path": int((~has_path).sum())
        }

    # Save clean dataset
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    report = {
        "source": str(INPUT_FILE),
        "output": str(OUTPUT_FILE),
        "original_records": int(len(pd.read_csv(INPUT_FILE))),
        "clean_records": int(len(df)),
        "invalid_urls_removed": invalid_count,
        "duplicate_urls_removed": duplicate_count,
        "label_mapping": {
            "0": "Phishing",
            "1": "Legitimate"
        },
        "label_counts": label_counts,
        "unique_domains_by_label": domain_counts,
        "https_distribution": https_distribution,
        "path_distribution": path_distribution
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== DATASET PREPARATION ==========")
    print("Original records:", report["original_records"])
    print("Clean records:", len(df))
    print("Invalid URLs removed:", invalid_count)
    print("Duplicate URLs removed:", duplicate_count)

    print("\nLabel counts:")
    print(df["label"].value_counts().sort_index())

    print("\nUnique domains:")
    print(df.groupby("label")["domain"].nunique())

    print("\nPath distribution:")
    print(json.dumps(path_distribution, indent=4))

    print("\nClean dataset saved:", OUTPUT_FILE)
    print("Dataset report saved:", REPORT_FILE)


if __name__ == "__main__":
    main()
