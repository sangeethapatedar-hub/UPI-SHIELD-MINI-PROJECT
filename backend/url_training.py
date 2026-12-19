"""Shared, domain-separated splits for URL model training."""

from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


PHRESH_VALIDATION_SEED = 2026


def domain_groups(frame: pd.DataFrame) -> pd.Series:
    groups = []
    for url, domain in zip(frame["url"], frame["registrable_domain"]):
        registrable_domain = str(domain).strip().lower()
        if registrable_domain:
            groups.append(f"domain:{registrable_domain}")
        else:
            host = (urlsplit(str(url)).hostname or "").lower().rstrip(".")
            groups.append(f"host:{host or url}")
    return pd.Series(groups, index=frame.index)


def phreshphish_validation_groups(
    frame: pd.DataFrame,
    validation_fraction: float = 0.25,
    random_state: int = PHRESH_VALIDATION_SEED,
) -> set[str]:
    required_columns = {"label", "registrable_domain", "source", "url"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "URL training frame is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")

    frame = frame.reset_index(drop=True)
    phresh_mask = frame["source"].astype(str).str.contains(
        "phreshphish_train",
        regex=False,
    )
    phresh_positions = np.flatnonzero(phresh_mask.to_numpy())
    if not len(phresh_positions):
        raise ValueError("No PhreshPhish training rows are available.")

    groups = domain_groups(frame)
    phresh_groups = groups.iloc[phresh_positions]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=random_state,
    )
    _, validation_relative_positions = next(
        splitter.split(
            np.zeros((len(phresh_positions), 1)),
            frame.iloc[phresh_positions]["label"],
            phresh_groups,
        )
    )
    return set(
        phresh_groups.iloc[validation_relative_positions].tolist()
    )


def split_training_rows(
    frame: pd.DataFrame,
    validation_groups: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    frame = frame.reset_index(drop=True)
    if not validation_groups:
        raise ValueError("At least one validation domain is required.")

    phresh_mask = frame["source"].astype(str).str.contains(
        "phreshphish_train",
        regex=False,
    )
    groups = domain_groups(frame)
    validation_mask = phresh_mask & groups.isin(validation_groups)
    training_mask = ~groups.isin(validation_groups)
    training_indices = np.flatnonzero(training_mask.to_numpy())
    validation_indices = np.flatnonzero(validation_mask.to_numpy())

    if set(frame.iloc[validation_indices]["label"].astype(int)) != {0, 1}:
        raise ValueError(
            "The domain-separated PhreshPhish validation fold must contain both labels."
        )
    if set(groups.iloc[training_indices]).intersection(
        set(groups.iloc[validation_indices])
    ):
        raise RuntimeError("Training and validation domains overlap.")

    return training_indices, validation_indices


def split_phreshphish_validation(
    frame: pd.DataFrame,
    validation_fraction: float = 0.25,
    random_state: int = PHRESH_VALIDATION_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    validation_groups = phreshphish_validation_groups(
        frame,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )
    return split_training_rows(frame, validation_groups)
