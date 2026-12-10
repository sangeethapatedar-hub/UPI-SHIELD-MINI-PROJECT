
from urllib.parse import urlparse
import ipaddress


def extract_url_features(url):

    parsed = urlparse(url)
    domain = parsed.hostname or ""

    # Check whether domain is an IP address
    try:
        ipaddress.ip_address(domain)
        has_ip = 1
    except ValueError:
        has_ip = 0

    features = {
        "url_length": len(url),
        "domain_length": len(domain),
        "path_length": len(parsed.path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_question_marks": url.count("?"),
        "num_equal": url.count("="),
        "num_at": url.count("@"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_subdomains": max(domain.count(".") - 1, 0),
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_ip": has_ip,
        "has_obfuscation": int(
            "%" in url or "@" in url
        ),
        "has_suspicious_word": int(
            any(word in url.lower() for word in [
                "login", "verify", "bank",
                "secure", "update", "signin",
                "account", "payment"
            ])
        )
    }

    return features


if __name__ == "__main__":

    test_url = "http://example-login-verify.com"

    print("Testing URL:", test_url)
    print("\nExtracted Features:")

    for name, value in extract_url_features(test_url).items():
        print(f"{name}: {value}")
