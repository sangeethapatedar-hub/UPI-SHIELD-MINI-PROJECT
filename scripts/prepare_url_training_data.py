import csv
import ipaddress
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
URL_DATA_DIR = ROOT / "datasets" / "urls"
PHIUSIIL_PATH = URL_DATA_DIR / "phiusiil_clean.csv"
PHRESHPHISH_PATH = URL_DATA_DIR / "phreshphish_urls.csv"
TRAIN_OUTPUT_PATH = URL_DATA_DIR / "url_dataset_train.csv"
TEST_OUTPUT_PATH = URL_DATA_DIR / "url_dataset_test.csv"
REPORT_OUTPUT_PATH = ROOT / "docs" / "url_dataset_quality_report.md"
PSL_URL = "https://publicsuffix.org/list/public_suffix_list.dat"
PHRESH_TRAIN_SOURCE = "phreshphish_train"
PHRESH_TEST_SOURCE = "phreshphish_test"
LABELS = {0: "Phishing", 1: "Legitimate"}
OUTPUT_COLUMNS = [
    "url",
    "label",
    "source",
    "source_record_count",
    "registrable_domain",
]


def normalize_url(value):
    value = str(value).strip()

    if not value or re.search(r"\s", value):
        return None

    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").rstrip(".").lower()

        if scheme not in ("http", "https") or not hostname:
            return None

        port = parsed.port

        try:
            ipaddress.ip_address(hostname)
            normalized_host = (
                f"[{hostname}]" if ":" in hostname else hostname
            )
        except ValueError:
            normalized_host = hostname.encode("idna").decode("ascii")

        if port is not None and not (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        ):
            normalized_host = f"{normalized_host}:{port}"

        userinfo = (
            parsed.netloc.rsplit("@", 1)[0] + "@"
            if "@" in parsed.netloc
            else ""
        )
        normalized = urlunsplit((
            scheme,
            userinfo + normalized_host,
            parsed.path or "/",
            parsed.query,
            parsed.fragment,
        ))

        before_fragment = value.split("#", 1)[0]
        if "?" in before_fragment and not parsed.query:
            normalized += "?"
        if "#" in value and not parsed.fragment:
            normalized += "#"

        return normalized

    except (UnicodeError, ValueError):
        return None


def fetch_public_suffix_rules():
    request = Request(
        PSL_URL,
        headers={"User-Agent": "UPI-Shield-dataset-preparation/1.0"},
    )

    with urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8")

    if (
        "BEGIN ICANN DOMAINS" not in text
        or "BEGIN PRIVATE DOMAINS" not in text
    ):
        raise RuntimeError("The downloaded Public Suffix List is incomplete.")

    exact_rules = set()
    wildcard_rules = set()
    exception_rules = set()

    for raw_rule in text.splitlines():
        rule = raw_rule.strip()
        if not rule or rule.startswith("//"):
            continue

        if rule.startswith("!"):
            target = exception_rules
            rule = rule[1:]
        elif rule.startswith("*."):
            target = wildcard_rules
            rule = rule[2:]
        else:
            target = exact_rules

        try:
            target.add(rule.encode("idna").decode("ascii").lower())
        except UnicodeError as error:
            raise RuntimeError(
                f"Invalid internationalized rule in the Public Suffix List: {rule}"
            ) from error

    if len(exact_rules) < 1000 or "co.uk" not in exact_rules:
        raise RuntimeError("The downloaded Public Suffix List failed validation.")

    retrieved_at = datetime.now(timezone.utc).isoformat()
    return exact_rules, wildcard_rules, exception_rules, retrieved_at


def make_registrable_domain_lookup(exact_rules, wildcard_rules, exception_rules):
    cache = {}

    def lookup(hostname):
        if hostname in cache:
            return cache[hostname]

        try:
            host = (hostname or "").rstrip(".").lower()
            if not host:
                cache[hostname] = None
                return None

            try:
                ipaddress.ip_address(host)
                cache[hostname] = None
                return None
            except ValueError:
                pass

            labels = host.encode("idna").decode("ascii").split(".")
            if len(labels) < 2:
                cache[hostname] = None
                return None

            suffix_length = 1
            exception_length = 0

            for index in range(len(labels)):
                candidate = ".".join(labels[index:])
                candidate_length = len(labels) - index

                if candidate in exception_rules:
                    exception_length = max(
                        exception_length,
                        candidate_length,
                    )

                if candidate in exact_rules:
                    suffix_length = max(suffix_length, candidate_length)

                if (
                    index > 0
                    and candidate in wildcard_rules
                ):
                    suffix_length = max(
                        suffix_length,
                        candidate_length + 1,
                    )

            if exception_length:
                suffix_length = exception_length - 1

            if len(labels) <= suffix_length:
                result = None
            else:
                result = ".".join(labels[-(suffix_length + 1):])

            cache[hostname] = result
            return result

        except (UnicodeError, ValueError):
            cache[hostname] = None
            return None

    return lookup


def domain_group(hostname, registrable_domain):
    if registrable_domain:
        return f"domain:{registrable_domain}"

    host = (hostname or "").lower().rstrip(".")
    if not host:
        return None

    try:
        ipaddress.ip_address(host)
        return f"ip:{host}"
    except ValueError:
        return f"host:{host}"


def parse_label(value):
    try:
        label = int(str(value).strip())
    except (TypeError, ValueError):
        return None

    return label if label in LABELS else None


def load_source(path, url_column, source_name, allowed_sources, psl_lookup):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if url_column not in frame.columns or "label" not in frame.columns:
        raise ValueError(
            f"{path.name} must contain {url_column!r} and 'label' columns."
        )

    if source_name is None and "source" not in frame.columns:
        raise ValueError(f"{path.name} must contain a 'source' column.")

    source_counts = Counter()
    raw_label_counts = Counter()
    source_label_counts = defaultdict(Counter)
    invalid_url_rows = 0
    invalid_label_rows = 0
    unknown_source_rows = 0
    records = []

    for row in frame.to_dict("records"):
        url = normalize_url(row.get(url_column))
        label = parse_label(row.get("label"))
        source = source_name or str(row.get("source", "")).strip()

        source_counts[source or "<blank>"] += 1
        if label is not None:
            raw_label_counts[label] += 1
            source_label_counts[source or "<blank>"][label] += 1
        else:
            invalid_label_rows += 1

        if source_name is None and source not in allowed_sources:
            unknown_source_rows += 1
            continue
        if url is None:
            invalid_url_rows += 1
            continue
        if label is None:
            continue

        hostname = urlsplit(url).hostname or ""
        registrable = psl_lookup(hostname)
        records.append({
            "url": url,
            "label": label,
            "source": source,
            "registrable_domain": registrable or "",
            "domain_group": domain_group(hostname, registrable),
        })

    duplicate_counts = Counter(record["url"] for record in records)
    labels_by_url = defaultdict(set)
    for record in records:
        labels_by_url[record["url"]].add(record["label"])

    audit = {
        "rows": len(frame),
        "valid_rows": len(records),
        "label_counts": dict(raw_label_counts),
        "valid_label_counts": dict(
            Counter(record["label"] for record in records)
        ),
        "invalid_url_rows": invalid_url_rows,
        "invalid_label_rows": invalid_label_rows,
        "unknown_source_rows": unknown_source_rows,
        "duplicate_url_rows": sum(
            count - 1 for count in duplicate_counts.values()
        ),
        "duplicate_url_keys": sum(
            count > 1 for count in duplicate_counts.values()
        ),
        "conflicting_url_keys": sum(
            len(labels) > 1 for labels in labels_by_url.values()
        ),
        "source_counts": dict(source_counts),
        "source_label_counts": {
            source: dict(counts)
            for source, counts in source_label_counts.items()
        },
        "structure_by_label": structure_by_label(records),
        "registrable_domains_by_label": {
            label: len({
                record["registrable_domain"]
                for record in records
                if record["label"] == label
                and record["registrable_domain"]
            })
            for label in LABELS
        },
    }

    return records, audit


def structure_by_label(records):
    results = {}

    for label in LABELS:
        selected = [
            record for record in records
            if record["label"] == label
        ]
        urls = [record["url"] for record in selected]
        parsed_urls = [urlsplit(url) for url in urls]
        lengths = [len(url) for url in urls]
        subdomain_counts = []

        for record, parsed in zip(selected, parsed_urls):
            hostname = parsed.hostname or ""
            registrable = record["registrable_domain"]
            if registrable:
                subdomain_counts.append(
                    max(
                        0,
                        len(hostname.split("."))
                        - len(registrable.split(".")),
                    )
                )

        count = len(selected)
        results[label] = {
            "records": count,
            "https": sum(
                parsed.scheme == "https" for parsed in parsed_urls
            ),
            "www": sum(
                (parsed.hostname or "").startswith("www.")
                for parsed in parsed_urls
            ),
            "nonroot_path": sum(
                bool(parsed.path.strip("/")) for parsed in parsed_urls
            ),
            "query": sum(bool(parsed.query) for parsed in parsed_urls),
            "mean_url_length": round(mean(lengths), 2) if lengths else 0,
            "median_url_length": round(median(lengths), 2) if lengths else 0,
            "p90_url_length": (
                round(float(pd.Series(lengths).quantile(0.9)), 2)
                if lengths else 0
            ),
            "mean_subdomains": (
                round(mean(subdomain_counts), 2)
                if subdomain_counts else 0
            ),
            "median_subdomains": (
                round(median(subdomain_counts))
                if subdomain_counts else 0
            ),
            "no_registrable_domain": count - len(subdomain_counts),
        }

    return results


def collapse_records(records):
    by_url = defaultdict(list)
    for record in records:
        by_url[record["url"]].append(record)

    conflicting_urls = {
        url for url, duplicates in by_url.items()
        if len({record["label"] for record in duplicates}) > 1
    }

    collapsed = []
    same_label_duplicate_rows = 0

    for url, duplicates in by_url.items():
        if url in conflicting_urls:
            continue

        sources = sorted({record["source"] for record in duplicates})
        first = duplicates[0]
        collapsed.append({
            "url": url,
            "label": first["label"],
            "source": ";".join(sources),
            "source_values": set(sources),
            "source_record_count": len(duplicates),
            "registrable_domain": first["registrable_domain"],
            "domain_group": first["domain_group"],
        })
        same_label_duplicate_rows += len(duplicates) - 1

    return collapsed, conflicting_urls, same_label_duplicate_rows


def label_counts(records):
    counts = Counter(record["label"] for record in records)
    return {
        str(label): int(counts.get(label, 0))
        for label in LABELS
    }


def count_domains(records):
    return len({
        record["domain_group"]
        for record in records
        if record["domain_group"]
    })


def percent(count, total):
    return round((100 * count / total), 2) if total else 0


def build_report(
    source_audits,
    cross_source,
    split_audit,
    train_records,
    test_records,
    psl_retrieved_at,
):
    generated_at = datetime.now(timezone.utc).isoformat()
    lines = [
        "# URL Dataset Quality and Preparation",
        "",
        f"Generated: {generated_at}",
        "",
        "No model was trained. Both source datasets were left unchanged.",
        "",
        "Labels: `0 = phishing`, `1 = legitimate`.",
        "",
        "## Source audit",
        "",
        "| Source | Rows | Valid rows | Valid label 0 | Valid label 1 | "
        "Invalid URLs | Invalid labels |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for source_name, audit in source_audits.items():
        counts = audit["valid_label_counts"]
        lines.append(
            f"| {source_name} | {audit['rows']} | {audit['valid_rows']} "
            f"| {counts.get(0, 0)} | {counts.get(1, 0)} "
            f"| {audit['invalid_url_rows']} "
            f"| {audit['invalid_label_rows']} |"
        )

    phresh_source_counts = source_audits["phreshphish"]["source_counts"]
    phresh_partition_labels = source_audits["phreshphish"][
        "source_label_counts"
    ]
    lines.extend([
        "",
        "PhreshPhish imported partitions: "
        + ", ".join(
            f"`{source}={count} "
            f"(label 0={phresh_partition_labels.get(source, {}).get(0, 0)}, "
            f"label 1={phresh_partition_labels.get(source, {}).get(1, 0)})`"
            for source, count in sorted(phresh_source_counts.items())
        )
        + ".",
        "Raw PhreshPhish label counts include the one invalid-URL row; "
        "the valid label counts above exclude it.",
        "",
        "## URL structure by source and label",
        "",
        "| Source | Label | Rows | HTTPS | `www` | Non-root path | Query | "
        "Mean length | Median | P90 | Mean subdomains |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for source_name, audit in source_audits.items():
        for label, metrics in audit["structure_by_label"].items():
            total = metrics["records"]
            lines.append(
                f"| {source_name} | {label} ({LABELS[label]}) | {total} "
                f"| {percent(metrics['https'], total)}% "
                f"| {percent(metrics['www'], total)}% "
                f"| {percent(metrics['nonroot_path'], total)}% "
                f"| {percent(metrics['query'], total)}% "
                f"| {metrics['mean_url_length']} "
                f"| {metrics['median_url_length']} "
                f"| {metrics['p90_url_length']} "
                f"| {metrics['mean_subdomains']} |"
            )

    lines.extend([
        "",
        "URL structure uses normalized URLs. Subdomains are counted relative "
        "to the registrable domain; rows without one use exact-host grouping "
        "and are counted in the split summary.",
        "",
        "## Duplicate and domain overlap audit",
        "",
        f"- PhiUSIIL normalized duplicate URL rows: "
        f"{source_audits['phiusiil_clean']['duplicate_url_rows']} "
        f"across {source_audits['phiusiil_clean']['duplicate_url_keys']} keys; "
        f"{source_audits['phiusiil_clean']['conflicting_url_keys']} "
        "key has conflicting labels.",
        f"- PhreshPhish normalized duplicate URL rows: "
        f"{source_audits['phreshphish']['duplicate_url_rows']} "
        f"across {source_audits['phreshphish']['duplicate_url_keys']} keys; "
        f"{source_audits['phreshphish']['conflicting_url_keys']} "
        "keys have conflicting labels.",
        f"- Cross-source normalized URL keys shared: "
        f"{cross_source['shared_url_keys']} "
        f"({cross_source['same_label_url_keys']} same-label, "
        f"{cross_source['conflicting_label_url_keys']} conflicting-label).",
        f"- Registrable domains shared across source datasets: "
        f"{cross_source['shared_registrable_domains']} "
        f"(PhiUSIIL unique: {cross_source['phiusiil_registrable_domains']}; "
        f"PhreshPhish unique: {cross_source['phreshphish_registrable_domains']}).",
        f"- Normalized URL keys with conflicting labels were excluded: "
        f"{split_audit['conflicting_url_keys_excluded']}.",
        f"- Same-label duplicate rows collapsed in the combined sources: "
        f"{split_audit['same_label_duplicate_rows_collapsed']}.",
        "- `dataset_report.json` records 425 exact duplicate URLs removed "
        "during its earlier PhiUSIIL cleaning; this audit detects additional "
        "canonical duplicates after host/scheme/default-port/root-path "
        "normalization.",
        "",
        "## Prepared domain-independent split",
        "",
        "The PhreshPhish source-designated `test` partition is retained as "
        "the independent test set. Any training URL whose registrable domain "
        "(or exact host when no registrable domain exists) occurs in test was "
        "removed from training.",
        "",
        f"- Training rows: {len(train_records)}; labels "
        f"`{json.dumps(label_counts(train_records), sort_keys=True)}`; "
        f"domain groups: {count_domains(train_records)}.",
        f"- Independent test rows: {len(test_records)}; labels "
        f"`{json.dumps(label_counts(test_records), sort_keys=True)}`; "
        f"domain groups: {count_domains(test_records)}.",
        f"- Training rows removed to prevent test-domain overlap: "
        f"{split_audit['training_rows_removed_for_domain_overlap']} "
        f"across {split_audit['training_domains_removed']:,} domain groups.",
        f"- Remaining train/test domain-group overlap: "
        f"{split_audit['remaining_domain_overlap']}.",
        f"- Train rows using exact-host fallback (no PSL registrable domain): "
        f"{split_audit['train_host_fallback_rows']}; test rows: "
        f"{split_audit['test_host_fallback_rows']}.",
        "",
        "## Preparation and limitations",
        "",
        "- URL normalization lowercases scheme and host, converts hostnames "
        "to IDNA ASCII, removes trailing host dots and default ports, and "
        "treats an empty path as `/`. Paths, queries, fragments, and `www` "
        "are otherwise preserved.",
        "- Same-label duplicate URLs were collapsed and their source names "
        "and source-record count retained. Conflicting-label URL keys and "
        "invalid URLs were excluded; no labels were inferred.",
        "- Registrable domains use the official Public Suffix List, including "
        f"its private-domain section, fetched from `{PSL_URL}` at "
        f"{psl_retrieved_at}. The list was not copied into the repository.",
        "- PhiUSIIL and PhreshPhish have materially different URL structures. "
        "In particular, PhiUSIIL legitimate URLs are uniformly HTTPS, "
        "`www`-prefixed, and root-path-only, while PhreshPhish legitimate "
        "URLs include pathful and non-`www` examples. Source effects remain "
        "a training/evaluation limitation.",
        "- This preparation does not establish that either source is "
        "representative of current real-world traffic or that labels are "
        "independently verified.",
        "",
        "## Output files",
        "",
        f"- Training dataset: `{TRAIN_OUTPUT_PATH.relative_to(ROOT)}`",
        f"- Independent test dataset: `{TEST_OUTPUT_PATH.relative_to(ROOT)}`",
        f"- Preparation script: "
        f"`{Path(__file__).relative_to(ROOT)}`",
        "",
    ])

    return "\n".join(lines)


def main():
    if not PHIUSIIL_PATH.exists():
        raise FileNotFoundError(PHIUSIIL_PATH)
    if not PHRESHPHISH_PATH.exists():
        raise FileNotFoundError(PHRESHPHISH_PATH)

    exact_rules, wildcard_rules, exception_rules, psl_retrieved_at = (
        fetch_public_suffix_rules()
    )
    psl_lookup = make_registrable_domain_lookup(
        exact_rules,
        wildcard_rules,
        exception_rules,
    )
    psl_cases = {
        "www.example.co.uk": "example.co.uk",
        "www.ck": "www.ck",
        "a.b.ck": "a.b.ck",
    }
    for hostname, expected in psl_cases.items():
        if psl_lookup(hostname) != expected:
            raise RuntimeError(
                f"Public Suffix List validation failed for {hostname}."
            )

    phiusiil_records, phiusiil_audit = load_source(
        PHIUSIIL_PATH,
        "URL",
        "phiusiil_clean",
        set(),
        psl_lookup,
    )
    phresh_records, phresh_audit = load_source(
        PHRESHPHISH_PATH,
        "url",
        None,
        {PHRESH_TRAIN_SOURCE, PHRESH_TEST_SOURCE},
        psl_lookup,
    )

    phiusiil_urls = defaultdict(set)
    phresh_urls = defaultdict(set)
    for record in phiusiil_records:
        phiusiil_urls[record["url"]].add(record["label"])
    for record in phresh_records:
        phresh_urls[record["url"]].add(record["label"])

    shared_urls = set(phiusiil_urls) & set(phresh_urls)
    cross_source = {
        "shared_url_keys": len(shared_urls),
        "same_label_url_keys": sum(
            phiusiil_urls[url] == phresh_urls[url]
            for url in shared_urls
        ),
        "conflicting_label_url_keys": sum(
            phiusiil_urls[url] != phresh_urls[url]
            for url in shared_urls
        ),
        "phiusiil_registrable_domains": len({
            record["registrable_domain"]
            for record in phiusiil_records
            if record["registrable_domain"]
        }),
        "phreshphish_registrable_domains": len({
            record["registrable_domain"]
            for record in phresh_records
            if record["registrable_domain"]
        }),
        "shared_registrable_domains": len(
            {
                record["registrable_domain"]
                for record in phiusiil_records
                if record["registrable_domain"]
            }
            & {
                record["registrable_domain"]
                for record in phresh_records
                if record["registrable_domain"]
            }
        ),
    }

    collapsed, conflicting_urls, duplicate_rows_collapsed = collapse_records(
        phiusiil_records + phresh_records
    )

    test_records = [
        record for record in collapsed
        if PHRESH_TEST_SOURCE in record["source_values"]
    ]
    train_candidates = [
        record for record in collapsed
        if (
            "phiusiil_clean" in record["source_values"]
            or PHRESH_TRAIN_SOURCE in record["source_values"]
        )
        and PHRESH_TEST_SOURCE not in record["source_values"]
    ]

    if not test_records:
        raise RuntimeError(
            "No valid PhreshPhish test records are available for an "
            "independent test set."
        )

    test_domain_groups = {
        record["domain_group"]
        for record in test_records
        if record["domain_group"]
    }
    overlapping_train = [
        record for record in train_candidates
        if record["domain_group"] in test_domain_groups
    ]
    train_records = [
        record for record in train_candidates
        if record["domain_group"] not in test_domain_groups
    ]

    train_domain_groups = {
        record["domain_group"]
        for record in train_records
        if record["domain_group"]
    }
    remaining_overlap = len(train_domain_groups & test_domain_groups)
    if remaining_overlap:
        raise RuntimeError(
            f"Train/test registrable-domain overlap remains: {remaining_overlap}"
        )

    if (
        0 in label_counts(train_records).values()
        or 0 in label_counts(test_records).values()
    ):
        raise RuntimeError(
            "Prepared train and test datasets must each contain both labels."
        )

    train_output = pd.DataFrame([
        {column: record[column] for column in OUTPUT_COLUMNS}
        for record in train_records
    ], columns=OUTPUT_COLUMNS)
    test_output = pd.DataFrame([
        {column: record[column] for column in OUTPUT_COLUMNS}
        for record in test_records
    ], columns=OUTPUT_COLUMNS)

    if set(train_output["url"]) & set(test_output["url"]):
        raise RuntimeError("A normalized URL occurs in both output datasets.")

    split_audit = {
        "conflicting_url_keys_excluded": len(conflicting_urls),
        "same_label_duplicate_rows_collapsed": duplicate_rows_collapsed,
        "training_rows_removed_for_domain_overlap": len(overlapping_train),
        "training_domains_removed": len({
            record["domain_group"] for record in overlapping_train
        }),
        "remaining_domain_overlap": remaining_overlap,
        "train_host_fallback_rows": sum(
            not record["registrable_domain"] for record in train_records
        ),
        "test_host_fallback_rows": sum(
            not record["registrable_domain"] for record in test_records
        ),
    }

    report = build_report(
        {
            "phiusiil_clean": phiusiil_audit,
            "phreshphish": phresh_audit,
        },
        cross_source,
        split_audit,
        train_records,
        test_records,
        psl_retrieved_at,
    )

    TRAIN_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_output.to_csv(TRAIN_OUTPUT_PATH, index=False, quoting=csv.QUOTE_MINIMAL)
    test_output.to_csv(TEST_OUTPUT_PATH, index=False, quoting=csv.QUOTE_MINIMAL)
    REPORT_OUTPUT_PATH.write_text(report, encoding="utf-8")

    print(json.dumps({
        "phiusiil_rows": phiusiil_audit["rows"],
        "phiusiil_labels": phiusiil_audit["label_counts"],
        "phiusiil_valid_labels": phiusiil_audit["valid_label_counts"],
        "phreshphish_rows": phresh_audit["rows"],
        "phreshphish_labels": phresh_audit["label_counts"],
        "phreshphish_valid_labels": phresh_audit["valid_label_counts"],
        "phreshphish_source_counts": phresh_audit["source_counts"],
        "phreshphish_invalid_urls": phresh_audit["invalid_url_rows"],
        "cross_source_url_duplicates": cross_source,
        "conflicting_url_keys_excluded": split_audit["conflicting_url_keys_excluded"],
        "same_label_duplicate_rows_collapsed": duplicate_rows_collapsed,
        "train_rows": len(train_records),
        "train_labels": label_counts(train_records),
        "test_rows": len(test_records),
        "test_labels": label_counts(test_records),
        "train_rows_removed_for_test_domain_overlap": len(overlapping_train),
        "remaining_train_test_domain_overlap": remaining_overlap,
        "outputs": [
            str(TRAIN_OUTPUT_PATH),
            str(TEST_OUTPUT_PATH),
            str(REPORT_OUTPUT_PATH),
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
