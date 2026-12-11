
import pandas as pd
import torch

from torch.utils.data import Dataset
from sklearn.model_selection import GroupShuffleSplit

from backend.urlnet.preprocessing import URLPreprocessor


DATASET_PATH = "datasets/urls/phiusiil.csv"


class URLDataset(Dataset):

    def __init__(self, char_sequences, word_sequences, labels):

        self.chars = torch.tensor(
            char_sequences,
            dtype=torch.long
        )

        self.words = torch.tensor(
            word_sequences,
            dtype=torch.long
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.chars[index],
            self.words[index],
            self.labels[index]
        )


def load_and_split_dataset():

    print("Loading PhiUSIIL dataset...")

    df = pd.read_csv(DATASET_PATH)

    df = df.dropna(subset=["URL", "label"]).copy()

    df["URL"] = df["URL"].astype(str).str.strip()

    # Remove duplicate URLs
    df = df.drop_duplicates(subset=["URL"]).reset_index(drop=True)

    # Extract hostname for domain-level grouping
    from urllib.parse import urlparse

    def get_domain(url):
        parsed = urlparse(
            url if "://" in url else "https://" + url
        )
        return (parsed.hostname or "").lower()

    df["domain"] = df["URL"].apply(get_domain)

    df = df[df["domain"] != ""].reset_index(drop=True)

    # Group-based 70/15/15 split
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42
    )

    train_indices, remaining_indices = next(
        first_split.split(
            df,
            groups=df["domain"]
        )
    )

    train_df = df.iloc[train_indices].copy()
    remaining_df = df.iloc[remaining_indices].copy()

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    val_indices, test_indices = next(
        second_split.split(
            remaining_df,
            groups=remaining_df["domain"]
        )
    )

    val_df = remaining_df.iloc[val_indices].copy()
    test_df = remaining_df.iloc[test_indices].copy()

    # Verify domain separation
    train_domains = set(train_df["domain"])
    val_domains = set(val_df["domain"])
    test_domains = set(test_df["domain"])

    assert train_domains.isdisjoint(val_domains)
    assert train_domains.isdisjoint(test_domains)
    assert val_domains.isdisjoint(test_domains)

    print("\nDomain separation: PASSED")

    print("Training records:", len(train_df))
    print("Validation records:", len(val_df))
    print("Testing records:", len(test_df))

    print("Training domains:", len(train_domains))
    print("Validation domains:", len(val_domains))
    print("Testing domains:", len(test_domains))

    # IMPORTANT: Fit vocabularies on training URLs only
    processor = URLPreprocessor()

    processor.fit(train_df["URL"].tolist())

    print("\nCharacter vocabulary:", len(processor.char_vocab))
    print("Word vocabulary:", len(processor.word_vocab))

    train_chars, train_words = processor.transform(
        train_df["URL"].tolist()
    )

    val_chars, val_words = processor.transform(
        val_df["URL"].tolist()
    )

    test_chars, test_words = processor.transform(
        test_df["URL"].tolist()
    )

    # PhiUSIIL labels:
    # 0 = Phishing
    # 1 = Legitimate
    # Convert to:
    # 0 = Legitimate
    # 1 = Phishing
    train_labels = (train_df["label"] == 0).astype(int).tolist()
    val_labels = (val_df["label"] == 0).astype(int).tolist()
    test_labels = (test_df["label"] == 0).astype(int).tolist()

    train_dataset = URLDataset(
        train_chars, train_words, train_labels
    )

    val_dataset = URLDataset(
        val_chars, val_words, val_labels
    )

    test_dataset = URLDataset(
        test_chars, test_words, test_labels
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        processor
    )
