"""Audit V2 URL features on known-good and fictional URL examples, offline."""

import math
from collections import defaultdict

from backend.qr_analysis.url_features_v2 import (
    FEATURE_NAMES,
    extract_url_features,
)
from scripts.prepare_url_training_data import make_registrable_domain_lookup


SANITY_URLS = (
    ("GGL", "https://google.com/"),
    ("WIK", "https://wikipedia.org/"),
    ("WBD", "https://data.worldbank.org/"),
    ("GIT", "https://github.com/"),
    ("MS", "https://www.microsoft.com/"),
    ("PY", "https://docs.python.org/"),
)

LEGACY_SYNTHETIC_URLS = (
    (
        "P01",
        "https://account-verify.example/secure/login"
        "?session=demo123&continue=%2Fhome",
    ),
    (
        "P02",
        "http://secure-payment.example/update/billing?ref=TX-4921",
    ),
    (
        "P03",
        "https://support.wallet.example/restore/access?device=TEST-42",
    ),
    (
        "P04",
        "https://signin.account-check.example/verify/identity"
        "?session=DEMO_778",
    ),
    (
        "P05",
        "http://bonus-claim.example/gift/card?code=SAFE-EXAMPLE",
    ),
    (
        "P06",
        "https://secure.account.example/auth/confirm?return=%2Fhome",
    ),
    (
        "P07",
        "http://login-bank.example/urgent/verify"
        "?client=fictional&step=2",
    ),
    (
        "P08",
        "https://id-check.example/sign-in"
        "?email=user%40example.test",
    ),
    (
        "P09",
        "https://portal.xn--bcher-kva.example/security/update?step=2",
    ),
    (
        "P10",
        "https://account.example.test:8443/reset/password?mode=1#confirm",
    ),
)

LONG_QUERY = (
    "?reference=DEMO-REFERENCE-0123456789"
    "&stage=verification&return=%2Faccount"
)

MATCHED_PAIRS = (
    (
        "M01", "short/root/no-subdomain",
        "https://civic.example/?id=7",
        "https://claim.example/?id=7",
    ),
    (
        "M02", "long/root/no-subdomain",
        "http://harbor.example/" + LONG_QUERY,
        "http://wallet.example/" + LONG_QUERY,
    ),
    (
        "M03", "short/nested/no-subdomain",
        "https://anchor.example/signin?next=home",
        "https://secure.example/signin?next=home",
    ),
    (
        "M04", "long/nested/no-subdomain",
        "http://maple.example/account/recovery/confirm" + LONG_QUERY,
        "http://trust.example/account/recovery/confirm" + LONG_QUERY,
    ),
    (
        "M05", "short/root/subdomain",
        "https://portal.orbit.example/?id=7",
        "https://verify.bonus.example/?id=7",
    ),
    (
        "M06", "long/root/subdomain",
        "http://service.meadow.example/" + LONG_QUERY,
        "http://account.verify.example/" + LONG_QUERY,
    ),
    (
        "M07", "short/nested/subdomain",
        "https://main.stone.example/signin?next=home",
        "https://auth.login.example/signin?next=home",
    ),
    (
        "M08", "long/nested/subdomain",
        "http://portal.copper.example/account/recovery/confirm" + LONG_QUERY,
        "http://verify.access.example/account/recovery/confirm" + LONG_QUERY,
    ),
)

MATCHED_STRUCTURE_FEATURES = (
    "url_length",
    "scheme_is_https",
    "hostname_length",
    "hostname_label_count",
    "hostname_subdomain_count",
    "registrable_domain_available",
    "public_suffix_label_count",
    "hostname_longest_label_length",
    "hostname_digit_count",
    "hostname_digit_ratio",
    "hostname_letter_ratio",
    "hostname_hyphen_count",
    "hostname_underscore_count",
    "hostname_is_ip",
    "hostname_has_punycode",
    "path_length",
    "path_segment_count",
    "path_dot_count",
    "path_digit_count",
    "path_hyphen_count",
    "path_underscore_count",
    "path_percent_escape_count",
    "path_uppercase_count",
    "query_present",
    "query_length",
    "query_parameter_count",
    "query_digit_count",
    "query_hyphen_count",
    "query_underscore_count",
    "query_percent_escape_count",
    "query_uppercase_count",
    "fragment_present",
    "fragment_length",
    "fragment_digit_count",
)

SYSTEMATIC_DIFFERENCE_MIN_PAIRS = 6
SHORT_URL_MAX_LENGTH = 70
LONG_URL_MIN_LENGTH = 80


def _format_value(value):
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _extract_record(case_id, category, url, psl_lookup):
    result = {
        "case_id": case_id,
        "category": category,
        "url": url,
        "features": None,
        "error": None,
        "missing": [],
        "non_numeric": [],
        "non_finite": [],
        "schema_matches": False,
    }
    try:
        features = extract_url_features(
            url,
            registrable_domain_lookup=psl_lookup,
        )
        result["features"] = features
        result["missing"] = [
            name for name in FEATURE_NAMES
            if name not in features or features[name] is None
        ]
        result["non_numeric"] = [
            name for name, value in features.items()
            if type(value) not in (int, float)
        ]
        result["non_finite"] = [
            name for name, value in features.items()
            if type(value) in (int, float) and not math.isfinite(value)
        ]
        result["schema_matches"] = (
            len(features) == 37 and tuple(features) == FEATURE_NAMES
        )
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _print_sanity_check(results):
    print("REAL-URL SANITY CHECK (feature extraction only)")
    print("ID  | URL | Status | Missing | Non-finite | Schema")
    for result in results:
        print(
            f"{result['case_id']:3} | {result['url']} | "
            f"{'ERROR' if result['error'] else 'OK':5} | "
            f"{len(result['missing']):7} | "
            f"{len(result['non_finite']):10} | "
            f"{'yes' if result['schema_matches'] else 'no'}"
        )
        if result["error"]:
            print(f"     Extraction error: {result['error']}")


def _matched_pair_results(psl_lookup):
    pairs = []
    for pair_id, profile, leg_url, phish_url in MATCHED_PAIRS:
        leg = _extract_record(
            pair_id + "-L",
            "legitimate-style",
            leg_url,
            psl_lookup,
        )
        phish = _extract_record(
            pair_id + "-P",
            "phishing-style",
            phish_url,
            psl_lookup,
        )
        pairs.append(
            {
                "pair_id": pair_id,
                "profile": profile,
                "leg": leg,
                "phish": phish,
            }
        )
    return pairs


def _print_matched_comparison(pairs):
    print("\nMATCHED RESERVED-DOMAIN EXAMPLES")
    print(
        "Pair | Profile | Legitimate-style URL | Phishing-style URL | "
        "Length | Structure"
    )
    structure_errors = []
    for pair in pairs:
        leg = pair["leg"]
        phish = pair["phish"]
        leg_features = leg["features"]
        phish_features = phish["features"]
        matches = bool(leg_features and phish_features) and all(
            leg_features[name] == phish_features[name]
            for name in MATCHED_STRUCTURE_FEATURES
        )
        if not matches:
            structure_errors.append(pair["pair_id"])
        length = (
            f"{leg_features['url_length']}/{phish_features['url_length']}"
            if leg_features and phish_features else "error"
        )
        print(
            f"{pair['pair_id']} | {pair['profile']} | {leg['url']} | "
            f"{phish['url']} | {length} | "
            f"{'matched' if matches else 'MISMATCH'}"
        )

    print("\nMATCHED GROUP FEATURE COMPARISON (means; phishing minus legitimate)")
    print(
        "Feature".ljust(37)
        + " | Leg-style | Phish-style | Mean delta | P>L/P<L/tie | Systematic"
    )
    print("-" * 112)
    for feature_name in FEATURE_NAMES:
        leg_values = [
            pair["leg"]["features"][feature_name]
            for pair in pairs if pair["leg"]["features"] is not None
        ]
        phish_values = [
            pair["phish"]["features"][feature_name]
            for pair in pairs if pair["phish"]["features"] is not None
        ]
        if len(leg_values) != len(pairs) or len(phish_values) != len(pairs):
            print(f"{feature_name.ljust(37)} | extraction error")
            continue

        deltas = [
            pair["phish"]["features"][feature_name]
            - pair["leg"]["features"][feature_name]
            for pair in pairs
        ]
        phish_higher = sum(delta > 0 for delta in deltas)
        leg_higher = sum(delta < 0 for delta in deltas)
        ties = len(deltas) - phish_higher - leg_higher
        systematic = "no"
        if (
            phish_higher >= SYSTEMATIC_DIFFERENCE_MIN_PAIRS
            and leg_higher == 0
        ):
            systematic = f"phish higher ({phish_higher}/8)"
        elif (
            leg_higher >= SYSTEMATIC_DIFFERENCE_MIN_PAIRS
            and phish_higher == 0
        ):
            systematic = f"leg higher ({leg_higher}/8)"

        print(
            f"{feature_name.ljust(37)} | "
            f"{_format_value(sum(leg_values) / len(leg_values)):9} | "
            f"{_format_value(sum(phish_values) / len(phish_values)):11} | "
            f"{_format_value(sum(deltas) / len(deltas)):10} | "
            f"{phish_higher}/{leg_higher}/{ties:1}         | {systematic}"
        )

    for group_name, feature_key in (
        ("legitimate-style", "leg"),
        ("phishing-style", "phish"),
    ):
        records = [pair[feature_key] for pair in pairs]
        features = [record["features"] for record in records]
        if any(feature_set is None for feature_set in features):
            continue
        roots = sum(feature_set["path_segment_count"] == 0 for feature_set in features)
        nested = len(features) - roots
        queried = sum(feature_set["query_parameter_count"] > 0 for feature_set in features)
        subdomains = sum(feature_set["hostname_subdomain_count"] > 0 for feature_set in features)
        short = sum(feature_set["url_length"] < SHORT_URL_MAX_LENGTH for feature_set in features)
        long = sum(feature_set["url_length"] >= LONG_URL_MIN_LENGTH for feature_set in features)
        print(
            f"{group_name} coverage: root={roots}, nested={nested}, "
            f"with_query={queried}, subdomains={subdomains}, "
            f"short(<{SHORT_URL_MAX_LENGTH})={short}, "
            f"long(>={LONG_URL_MIN_LENGTH})={long}"
        )

    print(
        "Structure-match check: "
        f"{'all pairs matched' if not structure_errors else 'failed for ' + ', '.join(structure_errors)}"
    )
    return bool(structure_errors)


def _run_audit():
    # Inject local rules so extraction never invokes the network-backed PSL loader.
    psl_lookup = make_registrable_domain_lookup(
        {"com", "org", "net", "uk", "co.uk", "example", "test"},
        set(),
        set(),
    )
    sanity_results = [
        _extract_record(case_id, "sanity", url, psl_lookup)
        for case_id, url in SANITY_URLS
    ]
    legacy_results = [
        _extract_record(case_id, "legacy-synthetic", url, psl_lookup)
        for case_id, url in LEGACY_SYNTHETIC_URLS
    ]
    matched_pairs = _matched_pair_results(psl_lookup)
    all_results = sanity_results + legacy_results + [
        result
        for pair in matched_pairs
        for result in (pair["leg"], pair["phish"])
    ]
    vector_groups = defaultdict(list)
    for result in all_results:
        features = result["features"]
        if features is not None and result["schema_matches"] and not result["missing"]:
            vector_groups[
                tuple(features[name] for name in FEATURE_NAMES)
            ].append(result["case_id"])

    print("V2 URL FEATURE AUDIT (offline; reserved domains; no URLs visited)")
    _print_sanity_check(sanity_results)
    print(
        "\nExisting synthetic smoke URLs: "
        f"{sum(result['features'] is not None for result in legacy_results)}"
        f"/{len(legacy_results)} extracted"
    )
    structure_failed = _print_matched_comparison(matched_pairs)

    duplicates = [
        case_ids for case_ids in vector_groups.values()
        if len(case_ids) > 1
    ]
    exceptions = [result for result in all_results if result["error"]]
    successful = [
        result for result in all_results
        if result["features"] is not None
    ]
    print("\nCHECK SUMMARY")
    print(f"URLs: {len(all_results)} total; {len(successful)} extracted")
    print(
        "Missing values: "
        f"{sum(len(result['missing']) for result in all_results)}"
    )
    print(
        "Non-numeric values: "
        f"{sum(len(result['non_numeric']) for result in all_results)}"
    )
    print(
        "Non-finite values: "
        f"{sum(len(result['non_finite']) for result in all_results)}"
    )
    print(f"Unexpected exceptions: {len(exceptions)}")
    print(f"Duplicate feature-vector groups: {duplicates or 'none'}")
    return bool(
        exceptions
        or any(
            result["missing"]
            or result["non_numeric"]
            or result["non_finite"]
            or not result["schema_matches"]
            for result in all_results
        )
        or structure_failed
    )


if __name__ == "__main__":
    raise SystemExit(1 if _run_audit() else 0)
