
from urllib.parse import urlparse
import ipaddress
import math
from collections import Counter


def calculate_entropy(value):
    """Calculate Shannon character entropy."""
    if not value:
        return 0.0

    counts = Counter(value)
    total = len(value)

    entropy = 0.0

    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)

    return entropy


def extract_url_features(url):

    url = str(url).strip()

    if not url:
        raise ValueError("URL cannot be empty")

    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url)

    domain = (parsed.hostname or "").lower().strip(".")

    if not domain:
        raise ValueError("URL does not contain a valid hostname")

    path = parsed.path.strip("/")

    try:
        ipaddress.ip_address(domain)
        has_ip = 1
    except ValueError:
        has_ip = 0

    # Split hostname into labels
    labels = [
        label for label in domain.split(".")
        if label and label != "www"
    ]

    # Remove the final label (usually the TLD)
    core_labels = labels[:-1] if len(labels) > 1 else labels

    domain_body = "".join(core_labels)

    # Domain character statistics
    digit_count = sum(c.isdigit() for c in domain_body)
    letter_count = sum(c.isalpha() for c in domain_body)
    vowel_count = sum(c in "aeiou" for c in domain_body)

    domain_length = len(domain)

    features = {

        # Basic URL features
        "url_length": len(url),
        "domain_length": domain_length,

        # Path features
        "path_segment_count": len([
            segment for segment in path.split("/")
            if segment
        ]),
        "path_character_count": len(path),

        # URL character counts
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_question_marks": url.count("?"),
        "num_equal": url.count("="),
        "num_at": url.count("@"),
        "num_digits": sum(c.isdigit() for c in url),

        # Domain structure
        "num_subdomains": max(
            len(domain.split(".")) - 2, 0
        ),
        "domain_label_count": len(labels),
        "longest_label_length": max(
            [len(label) for label in labels],
            default=0
        ),

        # Domain character ratios
        "domain_digit_ratio": (
            digit_count / len(domain_body)
            if domain_body else 0
        ),

        "domain_vowel_ratio": (
            vowel_count / letter_count
            if letter_count else 0
        ),

        "domain_letter_ratio": (
            letter_count / len(domain_body)
            if domain_body else 0
        ),

        # Domain entropy
        "domain_entropy": calculate_entropy(domain_body),

        # TLD information
        "tld_length": (
            len(domain.split(".")[-1])
            if "." in domain else 0
        ),

        # Security-related indicators
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_ip": has_ip,

        "has_obfuscation": int(
            "%" in url or "@" in url
        ),

        "has_punycode": int("xn--" in domain),

        "has_suspicious_word": int(
            any(word in url.lower() for word in [
                "login", "verify", "bank", "secure",
                "update", "signin", "account", "payment"
            ])
        ),

        "has_query": int(bool(parsed.query)),
        "has_fragment": int(bool(parsed.fragment))
    }

    return features
