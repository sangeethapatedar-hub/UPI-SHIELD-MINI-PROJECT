import math

import pytest

from backend.qr_analysis.url_features_v2 import (
    FEATURE_NAMES,
    extract_url_features,
)
from scripts.prepare_url_training_data import make_registrable_domain_lookup


@pytest.fixture
def psl_lookup():
    return make_registrable_domain_lookup(
        {"com", "org", "uk", "co.uk", "de"},
        set(),
        set(),
    )


@pytest.fixture
def wildcard_exception_psl_lookup():
    return make_registrable_domain_lookup(
        {"com"},
        {"ck"},
        {"www.ck"},
    )


def test_feature_schema_is_stable_and_contains_no_domain_identity(psl_lookup):
    features = extract_url_features(
        "https://google.com/",
        registrable_domain_lookup=psl_lookup,
    )

    assert tuple(features) == FEATURE_NAMES
    assert len(FEATURE_NAMES) == 37
    assert "registrable_domain" not in features
    assert "has_suspicious_word" not in features


@pytest.mark.parametrize(
    ("url", "hostname_labels", "subdomains"),
    [
        ("https://google.com/", 2, 0),
        ("https://www.google.com/", 3, 1),
        ("https://data.worldbank.org/", 3, 1),
        ("https://docs.python.org/", 3, 1),
        ("https://github.com/login", 2, 0),
        ("https://example.co.uk/", 3, 0),
    ],
)
def test_hostname_features_use_normalized_psl_structure(
    psl_lookup,
    url,
    hostname_labels,
    subdomains,
):
    features = extract_url_features(
        url,
        registrable_domain_lookup=psl_lookup,
    )

    assert features["hostname_label_count"] == hostname_labels
    assert features["hostname_subdomain_count"] == subdomains
    assert features["registrable_domain_available"] == 1


def test_common_login_path_is_not_flagged_as_suspicious(psl_lookup):
    features = extract_url_features(
        "https://github.com/login",
        registrable_domain_lookup=psl_lookup,
    )

    assert features["path_segment_count"] == 1
    assert features["path_length"] == len("/login")
    assert "has_suspicious_word" not in features


def test_query_features_preserve_component_case(psl_lookup):
    features = extract_url_features(
        "https://Example.COM/SignIn?User=Alice2&Mode=Fast#Section9",
        registrable_domain_lookup=psl_lookup,
    )

    assert features["query_present"] == 1
    assert features["query_parameter_count"] == 2
    assert features["query_digit_count"] == 1
    assert features["path_uppercase_count"] == 2
    assert features["query_uppercase_count"] == 4
    assert features["fragment_present"] == 1
    assert features["fragment_digit_count"] == 1


def test_ipv4_hosts_have_no_dns_registrable_domain(psl_lookup):
    features = extract_url_features(
        "http://192.0.2.1/path?x=1",
        registrable_domain_lookup=psl_lookup,
    )

    assert features["hostname_is_ip"] == 1
    assert features["hostname_label_count"] == 0
    assert features["hostname_subdomain_count"] == 0
    assert features["registrable_domain_available"] == 0


def test_ipv6_hosts_are_normalized_as_ip_addresses(psl_lookup):
    features = extract_url_features(
        "http://[2001:db8::1]:8443/path",
        registrable_domain_lookup=psl_lookup,
    )

    assert features["hostname_is_ip"] == 1
    assert features["hostname_label_count"] == 0
    assert features["hostname_subdomain_count"] == 0
    assert features["registrable_domain_available"] == 0


def test_firebase_hostname_with_reserved_hyphen_pattern_is_supported(psl_lookup):
    features = extract_url_features(
        "https://cs--33129-view-mail-ups.firebaseapp.com/",
        registrable_domain_lookup=psl_lookup,
    )

    assert features["hostname_is_ip"] == 0
    assert features["hostname_label_count"] == 3
    assert features["hostname_subdomain_count"] == 1
    assert features["hostname_hyphen_count"] == 5
    assert features["registrable_domain_available"] == 1


def test_consecutive_hyphens_outside_reserved_positions_are_idna_valid(psl_lookup):
    features = extract_url_features(
        "https://ab-cd--ef.com/",
        registrable_domain_lookup=psl_lookup,
    )

    assert features["hostname_hyphen_count"] == 3
    assert features["registrable_domain_available"] == 1


@pytest.mark.parametrize(
    "url",
    [
        "http://www.xn--rihy934p.ws/",
        "http://www." + "\U0001f47d\u2328" + ".ws/",
    ],
)
def test_emoji_a_label_and_unicode_hostname_are_rejected(psl_lookup, url):
    with pytest.raises(ValueError, match="Hostname is not valid IDNA") as error:
        extract_url_features(url, registrable_domain_lookup=psl_lookup)

    assert getattr(error.value.__cause__, "code", None) == "disallowed_codepoint"


def test_idn_and_trailing_dot_are_normalized(psl_lookup):
    idn_features = extract_url_features(
        "https://bücher.de./",
        registrable_domain_lookup=psl_lookup,
    )
    regular_features = extract_url_features(
        "https://www.google.com/",
        registrable_domain_lookup=psl_lookup,
    )
    trailing_dot_features = extract_url_features(
        "https://www.google.com./",
        registrable_domain_lookup=psl_lookup,
    )

    assert idn_features["hostname_has_punycode"] == 1
    assert idn_features["registrable_domain_available"] == 1
    hostname_feature_names = [
        name for name in FEATURE_NAMES
        if name.startswith("hostname_")
        or name in {
            "registrable_domain_available",
            "public_suffix_label_count",
        }
    ]
    assert {
        name: trailing_dot_features[name]
        for name in hostname_feature_names
    } == {
        name: regular_features[name]
        for name in hostname_feature_names
    }


@pytest.mark.parametrize(
    ("unicode_host", "punycode_host"),
    [
        ("bücher.de", "xn--bcher-kva.de"),
        ("faß.de", "xn--fa-hia.de"),
    ],
)
def test_unicode_and_punycode_hosts_have_identical_hostname_features(
    psl_lookup,
    unicode_host,
    punycode_host,
):
    unicode_features = extract_url_features(
        f"https://{unicode_host}/",
        registrable_domain_lookup=psl_lookup,
    )
    punycode_features = extract_url_features(
        f"https://{punycode_host}/",
        registrable_domain_lookup=psl_lookup,
    )
    hostname_feature_names = [
        name for name in FEATURE_NAMES
        if name.startswith("hostname_")
        or name in {
            "registrable_domain_available",
            "public_suffix_label_count",
        }
    ]

    assert {
        name: unicode_features[name]
        for name in hostname_feature_names
    } == {
        name: punycode_features[name]
        for name in hostname_feature_names
    }


def test_psl_wildcard_and_exception_rules(wildcard_exception_psl_lookup):
    wildcard_domain = extract_url_features(
        "https://a.b.ck/",
        registrable_domain_lookup=wildcard_exception_psl_lookup,
    )
    wildcard_suffix_only = extract_url_features(
        "https://b.ck/",
        registrable_domain_lookup=wildcard_exception_psl_lookup,
    )
    exception_domain = extract_url_features(
        "https://www.ck/",
        registrable_domain_lookup=wildcard_exception_psl_lookup,
    )
    exception_subdomain = extract_url_features(
        "https://x.www.ck/",
        registrable_domain_lookup=wildcard_exception_psl_lookup,
    )

    assert wildcard_domain["registrable_domain_available"] == 1
    assert wildcard_domain["hostname_subdomain_count"] == 0
    assert wildcard_domain["public_suffix_label_count"] == 2
    assert wildcard_suffix_only["registrable_domain_available"] == 0
    assert exception_domain["registrable_domain_available"] == 1
    assert exception_domain["hostname_subdomain_count"] == 0
    assert exception_subdomain["hostname_subdomain_count"] == 1


@pytest.mark.parametrize(
    "url",
    [
        "https://-bad.com/",
        "https://bad_name.com/",
        "https://999.999.999.999/",
    ],
)
def test_invalid_hostnames_are_rejected(psl_lookup, url):
    with pytest.raises(ValueError):
        extract_url_features(url, registrable_domain_lookup=psl_lookup)


def test_malformed_percent_escapes_are_counted_only_when_valid(psl_lookup):
    features = extract_url_features(
        "https://example.com/a%2G?good=%2F&bad=%zz",
        registrable_domain_lookup=psl_lookup,
    )

    assert features["path_percent_escape_count"] == 0
    assert features["query_percent_escape_count"] == 1
    assert features["query_parameter_count"] == 2


def test_all_features_are_numeric_finite_and_stably_ordered(psl_lookup):
    urls = [
        "https://example.com/",
        "http://192.0.2.1/path",
        "http://[2001:db8::1]:8443/path?x=%2F",
        "https://example.com/a%2G?b=%zz",
    ]

    for url in urls:
        features = extract_url_features(
            url,
            registrable_domain_lookup=psl_lookup,
        )

        assert tuple(features) == FEATURE_NAMES
        assert len(features) == 37
        assert all(type(value) in (int, float) for value in features.values())
        assert all(math.isfinite(value) for value in features.values())


@pytest.mark.parametrize(
    "url",
    [
        "not a URL",
        "https://[::1",
        "https:///missing-host",
        "https://example.com:bad/",
    ],
)
def test_malformed_urls_raise_value_error(psl_lookup, url):
    with pytest.raises(ValueError):
        extract_url_features(url, registrable_domain_lookup=psl_lookup)
