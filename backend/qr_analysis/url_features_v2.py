"""URL feature schema v2 with component-scoped, PSL-aware measurements.

The ordered numeric schema is exposed as FEATURE_NAMES. Hostnames use
lowercase UTS #46 ASCII normalization, with a narrow LDH fallback for ASCII
hostnames rejected only by IDNA's reserved hyphen-position rule. Path, query,
and fragment text retain their original case. A leading ``www`` is treated as
an ordinary hostname label, not as a trust signal. Registrable-domain strings
are used only for PSL calculations and are never returned as model features.

The default PSL lookup lazily reuses the project preparation script's
validated Public Suffix List loader. Callers and tests may inject a lookup
function to avoid network access.
"""

import ipaddress
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qsl, urlsplit

import idna


FEATURE_NAMES = (
    "url_length",
    "scheme_is_https",
    "url_has_userinfo",
    "hostname_length",
    "hostname_label_count",
    "hostname_subdomain_count",
    "registrable_domain_available",
    "public_suffix_label_count",
    "hostname_longest_label_length",
    "hostname_digit_count",
    "hostname_digit_ratio",
    "hostname_letter_ratio",
    "hostname_vowel_ratio",
    "hostname_entropy",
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

RegistrableDomainLookup = Callable[[str], str | None]
_PERCENT_ESCAPE = re.compile(r"%[0-9a-fA-F]{2}")
_NUMERIC_HOSTNAME = re.compile(r"[0-9.]+")
_ASCII_LDH_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")


_OFFLINE_PSL_PATH = Path(__file__).resolve().with_name("psl_suffixes.txt")


def _make_offline_psl_lookup(exact_rules: set[str]) -> RegistrableDomainLookup:
    cache: dict[str, str | None] = {}

    def lookup(hostname: str) -> str | None:
        if hostname in cache:
            return cache[hostname]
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
        labels = host.split(".")
        if len(labels) < 2:
            cache[hostname] = None
            return None
        suffix_length = 1
        for index in range(len(labels)):
            candidate = ".".join(labels[index:])
            if candidate in exact_rules:
                suffix_length = max(suffix_length, len(labels) - index)
        if len(labels) <= suffix_length:
            result = None
        else:
            result = ".".join(labels[-(suffix_length + 1):])
        cache[hostname] = result
        return result

    return lookup


@lru_cache(maxsize=1)
def _default_registrable_domain_lookup() -> RegistrableDomainLookup:
    if _OFFLINE_PSL_PATH.is_file():
        exact_rules = {
            line.strip().lower()
            for line in _OFFLINE_PSL_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("//")
        }
        return _make_offline_psl_lookup(exact_rules)

    from scripts.prepare_url_training_data import (
        fetch_public_suffix_rules,
        make_registrable_domain_lookup,
    )

    exact_rules, wildcard_rules, exception_rules, _ = (
        fetch_public_suffix_rules()
    )
    return make_registrable_domain_lookup(
        exact_rules,
        wildcard_rules,
        exception_rules,
    )


def _is_ascii_ldh_hostname(hostname: str) -> bool:
    if not hostname.isascii():
        return False
    labels = hostname.split(".")
    return all(
        label
        and not label.lower().startswith("xn--")
        and _ASCII_LDH_LABEL.fullmatch(label)
        for label in labels
    )


def _normalize_hostname(hostname: str) -> tuple[str, bool]:
    if hostname.endswith(".."):
        raise ValueError("Hostname has multiple trailing dots.")
    if hostname.endswith("."):
        hostname = hostname[:-1]
    if not hostname:
        raise ValueError("URL has an empty hostname.")

    try:
        address = ipaddress.ip_address(hostname)
        return address.compressed.lower(), True
    except ValueError:
        pass

    if _NUMERIC_HOSTNAME.fullmatch(hostname):
        raise ValueError("Hostname is not a valid IPv4 address.")

    try:
        normalized = idna.encode(
            hostname,
            uts46=True,
            std3_rules=True,
        ).decode("ascii").lower()
    except idna.IDNAError as error:
        if (
            getattr(error, "code", None) == "hyphen_3_4"
            and _is_ascii_ldh_hostname(hostname)
        ):
            # IDNA reserves hyphens 3-4 for A-labels; DNS LDH names may use them.
            normalized = hostname.lower()
        else:
            raise ValueError(f"Hostname is not valid IDNA: {error}") from error

    labels = normalized.split(".")
    if (
        len(normalized) > 253
        or any(not label or len(label) > 63 for label in labels)
    ):
        raise ValueError("Hostname has invalid DNS labels.")

    return normalized, False


def _count_digits(value: str) -> int:
    return sum(character.isdigit() for character in value)


def _count_uppercase(value: str) -> int:
    return sum(character.isupper() for character in value)


def _character_entropy(value: str) -> float:
    if not value:
        return 0.0
    return -sum(
        (count / len(value)) * math.log2(count / len(value))
        for count in (value.count(character) for character in set(value))
    )


def _validate_registrable_domain(
    hostname: str,
    registrable_domain: str | None,
) -> str | None:
    if not registrable_domain:
        return None

    try:
        normalized, is_ip = _normalize_hostname(registrable_domain)
        if is_ip:
            raise ValueError("PSL lookup returned an IP address.")
    except ValueError as error:
        raise ValueError("PSL lookup returned an invalid domain.") from error
    if hostname != normalized and not hostname.endswith("." + normalized):
        raise ValueError(
            "PSL lookup returned a registrable domain outside the hostname."
        )
    return normalized


def extract_url_features(
    url: str,
    *,
    registrable_domain_lookup: RegistrableDomainLookup | None = None,
) -> dict[str, int | float]:
    """Extract the stable v2 numeric feature schema from an HTTP(S) URL."""
    value = str(url).strip()
    if not value or any(character.isspace() for character in value):
        raise ValueError("URL must be non-empty and contain no whitespace.")

    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError as error:
        raise ValueError("URL is malformed.") from error

    scheme = parsed.scheme.lower()
    raw_hostname = parsed.hostname
    if scheme not in {"http", "https"} or not parsed.netloc or not raw_hostname:
        raise ValueError("URL must have an HTTP(S) scheme and hostname.")

    hostname, is_ip = _normalize_hostname(raw_hostname)
    labels = [] if is_ip else hostname.split(".")
    lookup = registrable_domain_lookup or _default_registrable_domain_lookup()
    registrable_domain = None if is_ip else lookup(hostname)
    registrable_domain = _validate_registrable_domain(
        hostname,
        registrable_domain,
    )

    if registrable_domain:
        registrable_labels = registrable_domain.split(".")
        subdomain_count = max(0, len(labels) - len(registrable_labels))
        public_suffix_label_count = max(0, len(registrable_labels) - 1)
    else:
        subdomain_count = 0
        public_suffix_label_count = 0

    hostname_characters = hostname.replace(".", "")
    hostname_character_count = len(hostname_characters)
    hostname_digits = _count_digits(hostname_characters)
    hostname_letters = sum(
        character.isalpha() for character in hostname_characters
    )
    hostname_vowels = sum(
        character in "aeiou" for character in hostname_characters
    )
    path = parsed.path
    query = parsed.query
    fragment = parsed.fragment
    query_marker_present = "?" in value.split("#", 1)[0]
    fragment_marker_present = "#" in value

    features = {
        "url_length": len(value),
        "scheme_is_https": int(scheme == "https"),
        "url_has_userinfo": int("@" in parsed.netloc),
        "hostname_length": len(hostname),
        "hostname_label_count": len(labels),
        "hostname_subdomain_count": subdomain_count,
        "registrable_domain_available": int(registrable_domain is not None),
        "public_suffix_label_count": public_suffix_label_count,
        "hostname_longest_label_length": max(
            (len(label) for label in labels),
            default=0,
        ),
        "hostname_digit_count": hostname_digits,
        "hostname_digit_ratio": (
            hostname_digits / hostname_character_count
            if hostname_character_count else 0.0
        ),
        "hostname_letter_ratio": (
            hostname_letters / hostname_character_count
            if hostname_character_count else 0.0
        ),
        "hostname_vowel_ratio": (
            hostname_vowels / hostname_character_count
            if hostname_character_count else 0.0
        ),
        "hostname_entropy": _character_entropy(hostname_characters),
        "hostname_hyphen_count": hostname.count("-"),
        "hostname_underscore_count": hostname.count("_"),
        "hostname_is_ip": int(is_ip),
        "hostname_has_punycode": int(
            any(label.startswith("xn--") for label in labels)
        ),
        "path_length": len(path),
        "path_segment_count": sum(bool(segment) for segment in path.split("/")),
        "path_dot_count": path.count("."),
        "path_digit_count": _count_digits(path),
        "path_hyphen_count": path.count("-"),
        "path_underscore_count": path.count("_"),
        "path_percent_escape_count": len(_PERCENT_ESCAPE.findall(path)),
        "path_uppercase_count": _count_uppercase(path),
        "query_present": int(query_marker_present),
        "query_length": len(query),
        "query_parameter_count": len(
            parse_qsl(query, keep_blank_values=True)
        ),
        "query_digit_count": _count_digits(query),
        "query_hyphen_count": query.count("-"),
        "query_underscore_count": query.count("_"),
        "query_percent_escape_count": len(_PERCENT_ESCAPE.findall(query)),
        "query_uppercase_count": _count_uppercase(query),
        "fragment_present": int(fragment_marker_present),
        "fragment_length": len(fragment),
        "fragment_digit_count": _count_digits(fragment),
    }

    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("Feature output does not match the v2 schema.")
    return features
