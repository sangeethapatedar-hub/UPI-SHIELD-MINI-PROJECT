"""Build V2 URL feature CSVs using the datasets' local domain assignments."""

import ipaddress
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from backend.qr_analysis.url_features_v2 import (
    FEATURE_NAMES,
    _normalize_hostname,
    extract_url_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets" / "urls"
SPLITS = {
    "train": (
        DATASET_DIR / "url_dataset_train.csv",
        DATASET_DIR / "url_dataset_v2_train.csv",
    ),
    "test": (
        DATASET_DIR / "url_dataset_test.csv",
        DATASET_DIR / "url_dataset_v2_test.csv",
    ),
}
CHUNK_SIZE = 5000
REQUIRED_COLUMNS = {"url", "label", "registrable_domain"}


def _normalize_hostname_for_lookup(url):
    try:
        hostname = urlsplit(str(url).strip()).hostname
    except ValueError:
        return None
    if not hostname:
        return None
    try:
        normalized, _ = _normalize_hostname(hostname)
        return normalized
    except ValueError:
        return None


def _normalize_domain(value, path, row_number):
    if not value:
        return None
    try:
        normalized, is_ip = _normalize_hostname(value)
        if is_ip:
            raise ValueError("Registrable domain cannot be an IP address.")
        return normalized
    except ValueError as error:
        raise ValueError(
            f"Invalid registrable_domain in {path}, row {row_number}: "
            f"{value!r}"
        ) from error


def _scan_inputs_and_build_local_lookup():
    metadata = {}
    hostname_domains = {}

    for split_name, (input_path, _) in SPLITS.items():
        if not input_path.is_file():
            raise FileNotFoundError(input_path)

        columns = pd.read_csv(input_path, dtype=str, keep_default_na=False, nrows=0).columns.tolist()
        missing_columns = REQUIRED_COLUMNS.difference(columns)
        if missing_columns:
            raise ValueError(
                f"{input_path} is missing required columns: "
                f"{sorted(missing_columns)}"
            )
        if len(columns) != len(set(columns)):
            raise ValueError(f"{input_path} contains duplicate column names.")
        if set(columns).intersection(FEATURE_NAMES):
            raise ValueError(
                f"{input_path} already contains one or more V2 feature columns."
            )

        split_metadata = {
            "columns": columns,
            "rows": 0,
            "labels": Counter(),
            "registrable_domains": set(),
        }
        for chunk in pd.read_csv(
            input_path,
            dtype=str,
            keep_default_na=False,
            chunksize=CHUNK_SIZE,
        ):
            for offset, row in enumerate(
                chunk[["url", "label", "registrable_domain"]].itertuples(
                    index=False,
                    name=None,
                )
            ):
                url, label, registrable_domain = row
                row_number = split_metadata["rows"] + offset + 2
                if label not in {"0", "1"}:
                    raise ValueError(
                        f"Unexpected label in {input_path}, row {row_number}: "
                        f"{label!r}; expected 0 (Phishing) or 1 (Legitimate)."
                    )
                split_metadata["labels"][label] += 1

                hostname = _normalize_hostname_for_lookup(url)
                try:
                    normalized_domain = _normalize_domain(
                        registrable_domain,
                        input_path,
                        row_number,
                    )
                except ValueError:
                    if hostname is not None:
                        raise
                    normalized_domain = None

                if normalized_domain:
                    try:
                        ipaddress.ip_address(hostname or "")
                    except ValueError:
                        split_metadata["registrable_domains"].add(
                            normalized_domain
                        )

                if hostname is None:
                    continue
                try:
                    ipaddress.ip_address(hostname)
                    continue
                except ValueError:
                    pass

                if normalized_domain and (
                    hostname != normalized_domain
                    and not hostname.endswith("." + normalized_domain)
                ):
                    raise ValueError(
                        f"URL hostname and registrable_domain disagree in "
                        f"{input_path}, row {row_number}: {url!r} maps to "
                        f"{normalized_domain!r}."
                    )
                if hostname in hostname_domains:
                    if hostname_domains[hostname] != normalized_domain:
                        raise ValueError(
                            f"Conflicting local registrable-domain assignments "
                            f"for hostname {hostname!r}: "
                            f"{hostname_domains[hostname]!r} and "
                            f"{normalized_domain!r}."
                        )
                else:
                    hostname_domains[hostname] = normalized_domain

            split_metadata["rows"] += len(chunk)

        metadata[split_name] = split_metadata

    def local_psl_lookup(hostname):
        if hostname not in hostname_domains:
            raise KeyError(
                f"No local registrable-domain assignment for {hostname!r}."
            )
        return hostname_domains[hostname]

    return metadata, local_psl_lookup


def _extract_split(split_name, input_path, staged_path, split_metadata, psl_lookup):
    row_count = 0
    label_counts = Counter()
    original_missing_cells = 0
    first_chunk = True
    original_columns = split_metadata["columns"]
    output_columns = original_columns + list(FEATURE_NAMES)

    for chunk in pd.read_csv(
        input_path,
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    ):
        feature_values = {name: [] for name in FEATURE_NAMES}
        original_missing_cells += int(
            chunk.loc[:, original_columns].eq("").to_numpy().sum()
        )

        for offset, row in enumerate(
            chunk[["url", "label"]].itertuples(index=False, name=None)
        ):
            url, label = row
            row_number = row_count + offset + 2
            try:
                features = extract_url_features(
                    url,
                    registrable_domain_lookup=psl_lookup,
                )
            except Exception as error:
                raise RuntimeError(
                    f"V2 extraction failed for {input_path}, row "
                    f"{row_number}, URL={url!r}: "
                    f"{type(error).__name__}: {error}"
                ) from error

            if tuple(features) != FEATURE_NAMES:
                raise RuntimeError(
                    f"Feature order mismatch for {input_path}, row "
                    f"{row_number}, URL={url!r}."
                )
            for name in FEATURE_NAMES:
                value = features[name]
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise RuntimeError(
                        f"Invalid feature {name!r} for {input_path}, row "
                        f"{row_number}, URL={url!r}: {value!r}."
                    )
                feature_values[name].append(value)

        for name in FEATURE_NAMES:
            chunk[name] = feature_values[name]
        chunk = chunk.loc[:, output_columns]
        chunk.to_csv(
            staged_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
        )
        first_chunk = False
        row_count += len(chunk)
        label_counts.update(chunk["label"].tolist())

    if first_chunk:
        raise ValueError(f"No data rows found in {input_path}.")
    return {
        "rows": row_count,
        "labels": label_counts,
        "original_missing_cells": original_missing_cells,
    }


def _validate_staged_output(
    input_path,
    staged_path,
    original_columns,
    expected_rows,
    expected_labels,
    expected_original_missing_cells,
):
    source_chunks = pd.read_csv(
        input_path,
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    )
    output_chunks = pd.read_csv(
        staged_path,
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    )
    output_rows = 0
    output_labels = Counter()
    missing_feature_values = 0
    non_finite_feature_values = 0
    output_original_missing_cells = 0

    for source_chunk in source_chunks:
        try:
            output_chunk = next(output_chunks)
        except StopIteration as error:
            raise RuntimeError(
                f"Output ended before the input rows in {input_path}."
            ) from error

        expected_columns = original_columns + list(FEATURE_NAMES)
        if output_chunk.columns.tolist() != expected_columns:
            raise RuntimeError(
                f"Output column order mismatch for {staged_path}."
            )
        if not source_chunk.equals(output_chunk.loc[:, original_columns]):
            raise RuntimeError(
                f"Original row values or order changed in {staged_path}."
            )

        output_rows += len(output_chunk)
        output_labels.update(output_chunk["label"].tolist())
        output_original_missing_cells += int(
            output_chunk.loc[:, original_columns].eq("").to_numpy().sum()
        )
        feature_frame = output_chunk.loc[:, FEATURE_NAMES]
        missing_feature_values += int(
            feature_frame.eq("").to_numpy().sum()
        )
        numeric_features = feature_frame.apply(
            pd.to_numeric,
            errors="coerce",
        ).to_numpy(dtype=float)
        non_finite_feature_values += int(
            (~np.isfinite(numeric_features)).sum()
        )

    try:
        next(output_chunks)
    except StopIteration:
        pass
    else:
        raise RuntimeError(f"Output contains extra rows: {staged_path}.")

    if output_rows != expected_rows:
        raise RuntimeError(
            f"Row-count mismatch for {staged_path}: "
            f"{output_rows} != {expected_rows}."
        )
    if output_labels != expected_labels:
        raise RuntimeError(
            f"Label counts changed in {staged_path}: "
            f"{output_labels} != {expected_labels}."
        )
    if output_original_missing_cells != expected_original_missing_cells:
        raise RuntimeError(
            f"Original blank-cell count changed in {staged_path}."
        )
    if missing_feature_values or non_finite_feature_values:
        raise RuntimeError(
            f"Invalid generated features in {staged_path}: "
            f"missing={missing_feature_values}, "
            f"non_finite={non_finite_feature_values}."
        )
    return {
        "rows": output_rows,
        "labels": output_labels,
        "missing_feature_values": missing_feature_values,
        "non_finite_feature_values": non_finite_feature_values,
        "original_missing_cells": output_original_missing_cells,
    }


def main():
    for _, output_path in SPLITS.values():
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {output_path}"
            )

    metadata, local_psl_lookup = _scan_inputs_and_build_local_lookup()
    overlap = (
        metadata["train"]["registrable_domains"]
        & metadata["test"]["registrable_domains"]
    )
    if overlap:
        sample_overlap = sorted(overlap)[:10]
        raise RuntimeError(
            f"Input train/test registrable-domain overlap: {len(overlap)} "
            f"domains; sample={sample_overlap}."
        )

    print("V2 dataset preparation (offline local registrable-domain lookup)")
    print("Label mapping: 0 = Phishing, 1 = Legitimate")
    print(
        "Local lookup: exact normalized hostnames mapped from each input "
        "row's existing registrable_domain column; no network PSL fetch."
    )
    for split_name in ("train", "test"):
        split_metadata = metadata[split_name]
        labels = split_metadata["labels"]
        print(
            f"{split_name} input: rows={split_metadata['rows']}, "
            f"label 0={labels.get('0', 0)}, "
            f"label 1={labels.get('1', 0)}, "
            f"registrable domains={len(split_metadata['registrable_domains'])}"
        )
    print(f"Input registrable-domain overlap: {len(overlap)}")

    with tempfile.TemporaryDirectory(
        prefix=".prepare_url_v2_",
        dir=DATASET_DIR,
    ) as temp_directory:
        staged_outputs = {}
        extraction_results = {}
        validation_results = {}

        for split_name, (input_path, output_path) in SPLITS.items():
            staged_path = Path(temp_directory) / output_path.name
            staged_outputs[split_name] = staged_path
            extraction_results[split_name] = _extract_split(
                split_name,
                input_path,
                staged_path,
                metadata[split_name],
                local_psl_lookup,
            )
            if (
                extraction_results[split_name]["rows"]
                != metadata[split_name]["rows"]
                or extraction_results[split_name]["labels"]
                != metadata[split_name]["labels"]
            ):
                raise RuntimeError(
                    f"Input row or label counts changed while processing "
                    f"{split_name}."
                )
            validation_results[split_name] = _validate_staged_output(
                input_path,
                staged_path,
                metadata[split_name]["columns"],
                metadata[split_name]["rows"],
                metadata[split_name]["labels"],
                extraction_results[split_name]["original_missing_cells"],
            )

        for split_name, (_, output_path) in SPLITS.items():
            os.replace(staged_outputs[split_name], output_path)

    train_domains = metadata["train"]["registrable_domains"]
    test_domains = metadata["test"]["registrable_domains"]
    output_overlap = train_domains & test_domains

    for split_name, (_, output_path) in SPLITS.items():
        result = validation_results[split_name]
        labels = result["labels"]
        print(
            f"{split_name}: rows={result['rows']}, "
            f"label 0={labels.get('0', 0)}, label 1={labels.get('1', 0)}, "
            f"missing V2 features={result['missing_feature_values']}, "
            f"non-finite V2 features={result['non_finite_feature_values']}, "
            f"preserved original blank cells={result['original_missing_cells']}"
        )
        print(f"  output: {output_path}")
    print(
        "Registrable-domain overlap: "
        f"{len(output_overlap)} (train={len(train_domains)}, "
        f"test={len(test_domains)})"
    )
    print(
        "Original columns and row order preserved; 37 V2 features appended "
        "in FEATURE_NAMES order."
    )


if __name__ == "__main__":
    main()
