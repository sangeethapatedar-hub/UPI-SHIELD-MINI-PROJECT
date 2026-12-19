import pandas as pd
import pytest

from backend.url_training import (
    domain_groups,
    split_phreshphish_validation,
)


def _training_frame():
    rows = []
    for domain_index in range(12):
        domain = f"example{domain_index}.com"
        for label in (0, 1):
            rows.append(
                {
                    "url": f"https://{domain}/path/{label}",
                    "registrable_domain": domain,
                    "source": "phreshphish_train",
                    "label": label,
                }
            )
    rows.append(
        {
            "url": "https://example0.com/",
            "registrable_domain": "example0.com",
            "source": "phiusiil_clean",
            "label": 1,
        }
    )
    return pd.DataFrame(rows)


def test_phresh_validation_is_both_class_and_domain_separated():
    frame = _training_frame()

    training_indices, validation_indices = split_phreshphish_validation(frame)
    training = frame.iloc[training_indices]
    validation = frame.iloc[validation_indices]

    assert set(validation["label"]) == {0, 1}
    assert validation["source"].str.contains("phreshphish_train").all()
    assert set(domain_groups(training)).isdisjoint(set(domain_groups(validation)))
    assert set(validation["registrable_domain"]).isdisjoint(
        set(training["registrable_domain"])
    )


def test_phresh_validation_rejects_missing_phreshphish_rows():
    frame = _training_frame()
    frame["source"] = "phiusiil_clean"

    with pytest.raises(ValueError, match="No PhreshPhish"):
        split_phreshphish_validation(frame)
