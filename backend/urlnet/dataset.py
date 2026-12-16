from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from backend.urlnet.preprocessing import URLPreprocessor


ROOT = Path(__file__).resolve().parents[2]
TRAIN_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_train.csv"
TEST_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_test.csv"
RANDOM_SEED = 42


class URLDataset(Dataset):
    def __init__(self, char_sequences, word_sequences, labels):
        self.chars = torch.tensor(char_sequences, dtype=torch.long)
        self.words = torch.tensor(word_sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.chars[index],
            self.words[index],
            self.labels[index],
        )


def _domain_groups(frame: pd.DataFrame) -> pd.Series:
    groups = []
    for url, domain in zip(frame["url"], frame["registrable_domain"]):
        dom = str(domain).strip().lower()
        if dom:
            groups.append(f"domain:{dom}")
        else:
            host = (urlsplit(str(url)).hostname or "").lower().rstrip(".")
            groups.append(f"host:{host or url}")
    return pd.Series(groups, index=frame.index)


def load_and_split_dataset():
    print("Loading combined domain-separated URL datasets...")

    train_all = pd.read_csv(TRAIN_DATASET_PATH, dtype=str, keep_default_na=False)
    test_df = pd.read_csv(TEST_DATASET_PATH, dtype=str, keep_default_na=False)

    train_all["label"] = train_all["label"].astype(int)
    test_df["label"] = test_df["label"].astype(int)

    # Keep all PhreshPhish training URLs and a balanced, de-biased sample of
    # PhiUSIIL URLs (stripping artificial "www." on 65% of PhiUSIIL legitimate
    # URLs so bare-apex homepages like google.com are represented).
    phresh_df = train_all[
        train_all["source"].str.contains("phreshphish_train")
    ].copy()
    phi_df = train_all[train_all["source"] == "phiusiil_clean"].copy()

    phi_phish = phi_df[phi_df["label"] == 0].sample(
        n=min(14000, int((phi_df["label"] == 0).sum())),
        random_state=RANDOM_SEED,
    )
    phi_legit = phi_df[phi_df["label"] == 1].sample(
        n=min(20000, int((phi_df["label"] == 1).sum())),
        random_state=RANDOM_SEED,
    ).copy()

    rng = np.random.default_rng(RANDOM_SEED)
    strip_mask = rng.random(len(phi_legit)) < 0.65
    phi_legit.loc[strip_mask, "url"] = phi_legit.loc[
        strip_mask, "url"
    ].str.replace("https://www.", "https://", n=1, regex=False)

    pool_df = pd.concat(
        [phresh_df, phi_phish, phi_legit], ignore_index=True
    )
    pool_groups = _domain_groups(pool_df)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=RANDOM_SEED,
    )
    train_idx, val_idx = next(
        splitter.split(pool_df, pool_df["label"], pool_groups)
    )

    train_df = pool_df.iloc[train_idx].reset_index(drop=True)
    val_df = pool_df.iloc[val_idx].reset_index(drop=True)

    train_domains = set(pool_groups.iloc[train_idx])
    val_domains = set(pool_groups.iloc[val_idx])
    test_domains = set(_domain_groups(test_df))

    assert train_domains.isdisjoint(val_domains)
    assert train_domains.isdisjoint(test_domains)
    assert val_domains.isdisjoint(test_domains)

    print("\nDomain separation: PASSED")
    print("Training records:", len(train_df))
    print("Validation records:", len(val_df))
    print("Independent test records:", len(test_df))

    # Fit vocabularies on training URLs only
    processor = URLPreprocessor(
        max_char_length=200,
        max_word_length=50,
        max_word_vocab_size=50000,
        min_word_frequency=2,
    )
    processor.fit(train_df["url"].tolist())

    print("\nCharacter vocabulary:", len(processor.char_vocab))
    print("Word vocabulary:", len(processor.word_vocab))

    train_chars, train_words = processor.transform(train_df["url"].tolist())
    val_chars, val_words = processor.transform(val_df["url"].tolist())
    test_chars, test_words = processor.transform(test_df["url"].tolist())

    # Dataset labels: 0 = Phishing, 1 = Legitimate
    # URLNet labels: 0 = Legitimate, 1 = Phishing
    train_labels = (train_df["label"] == 0).astype(int).tolist()
    val_labels = (val_df["label"] == 0).astype(int).tolist()
    test_labels = (test_df["label"] == 0).astype(int).tolist()

    return (
        URLDataset(train_chars, train_words, train_labels),
        URLDataset(val_chars, val_words, val_labels),
        URLDataset(test_chars, test_words, test_labels),
        processor,
    )
