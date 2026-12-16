
from pathlib import Path
import csv
from datasets import load_dataset

# Project paths
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "urls" / "phreshphish_urls.csv"

# Maximum records to import
MAX_TRAIN = 20000
MAX_TEST = 10000


def export_split(split_name, limit, writer):
    print(f"\nLoading {split_name} split...")

    dataset = load_dataset(
        "phreshphish/phreshphish",
        split=split_name,
        streaming=True
    )

    count = 0
    skipped = 0

    for row in dataset:
        url = str(row.get("url") or "").strip()
        label = str(row.get("label") or "").strip().lower()

        # Validate URL
        if not url.startswith(("http://", "https://")):
            skipped += 1
            continue

        # Convert labels to project convention
        if label in ("phish", "phishing", "malicious", "1"):
            numeric_label = 0
        elif label in ("benign", "legitimate", "safe", "0"):
            numeric_label = 1
        else:
            skipped += 1
            continue

        writer.writerow({
            "url": url,
            "label": numeric_label,
            "source": f"phreshphish_{split_name}"
        })

        count += 1

        if count >= limit:
            break

    print(f"Exported: {count}")
    print(f"Skipped: {skipped}")


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["url", "label", "source"]
        )

        writer.writeheader()

        export_split("train", MAX_TRAIN, writer)
        export_split("test", MAX_TEST, writer)

    print("\nImport completed.")
    print(f"Output file: {OUTPUT}")
    print("Label convention: 0 = Phishing, 1 = Legitimate")


if __name__ == "__main__":
    main()
