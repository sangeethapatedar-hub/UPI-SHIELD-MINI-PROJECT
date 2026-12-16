
import re
import math
from urllib.parse import urlsplit


def extract_url_features(url):
    url = str(url).strip().lower()

    # Parse URL safely
    try:
        parsed = urlsplit(url)
        domain = parsed.hostname or ""
        path = parsed.path or ""
        query = parsed.query or ""
    except ValueError:
        domain = ""
        path = ""
        query = ""

    # Remove www. for domain analysis
    if domain.startswith("www."):
        domain = domain[4:]

    # Domain labels
    domain_labels = domain.split(".") if domain else []
    domain_label_count = len(domain_labels)

    # Subdomain count
    num_subdomains = max(0, domain_label_count - 2)

    # Domain statistics
    domain_length = len(domain)
    domain_digits = sum(c.isdigit() for c in domain)
    domain_letters = sum(c.isalpha() for c in domain)

    domain_digit_ratio = (
        domain_digits / domain_length if domain_length else 0
    )

    domain_letter_ratio = (
        domain_letters / domain_length if domain_length else 0
    )

    domain_vowel_ratio = (
        sum(c in "aeiou" for c in domain) / domain_length
        if domain_length else 0
    )

    # Domain entropy
    if domain:
        probabilities = [
            domain.count(char) / len(domain)
            for char in set(domain)
        ]
        domain_entropy = -sum(
            p * math.log2(p) for p in probabilities
        )
    else:
        domain_entropy = 0

    # Suspicious words:
    # Check URL path and query, not the domain.
    suspicious_words = [
        "login", "verify", "bank", "secure",
        "update", "signin", "account", "payment"
    ]

    path_and_query = path + " " + query

    has_suspicious_word = any(
        word in path_and_query
        for word in suspicious_words
    )

    # Detect IP address
    has_ip = bool(
        re.fullmatch(
            r"(?:\d{1,3}\.){3}\d{1,3}",
            domain
        )
    )

    # Detect obfuscation
    has_obfuscation = (
        "@" in url
        or "%" in url
        or "\\" in url
    )

    # Detect punycode
    has_punycode = "xn--" in domain

    # Path statistics
    path_segments = [
        segment for segment in path.split("/") if segment
    ]

    # Return features
    features = {
        "url_length": len(url),
        "domain_length": domain_length,
        "path_segment_count": len(path_segments),
        "path_character_count": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_question_marks": url.count("?"),
        "num_equal": url.count("="),
        "num_at": url.count("@"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_subdomains": num_subdomains,
        "domain_label_count": domain_label_count,
        "longest_label_length": max(
            (len(label) for label in domain_labels),
            default=0
        ),
        "domain_digit_ratio": domain_digit_ratio,
        "domain_vowel_ratio": domain_vowel_ratio,
        "domain_letter_ratio": domain_letter_ratio,
        "domain_entropy": domain_entropy,
        "tld_length": (
            len(domain_labels[-1]) if domain_labels else 0
        ),
        "has_https": int(parsed.scheme == "https"),
        "has_ip": int(has_ip),
        "has_obfuscation": int(has_obfuscation),
        "has_punycode": int(has_punycode),
        "has_suspicious_word": int(has_suspicious_word),
        "has_query": int(bool(query)),
        "has_fragment": int(bool(parsed.fragment))
    }

    return features
