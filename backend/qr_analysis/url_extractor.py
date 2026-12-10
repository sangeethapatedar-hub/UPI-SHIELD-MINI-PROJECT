
from urllib.parse import urlparse, parse_qs
import re


def analyze_content(content):

    # Clean extracted QR content
    content = content.strip().replace("\u00a0", "")

    if not content:
        return {
            "type": "empty",
            "message": "No content found"
        }

    # 1. Check for UPI payment QR
    if content.lower().startswith("upi://pay"):
        parsed = urlparse(content)
        params = parse_qs(parsed.query)

        return {
            "type": "upi_payment",
            "upi_id": params.get("pa", [None])[0],
            "payee_name": params.get("pn", [None])[0],
            "amount": params.get("am", [None])[0],
            "currency": params.get("cu", [None])[0],
            "transaction_note": params.get("tn", [None])[0]
        }

    # 2. Check for website URLs
    candidate = content

    if candidate.lower().startswith("www."):
        candidate = "https://" + candidate

    parsed = urlparse(candidate)

    if parsed.scheme.lower() in ("http", "https") and parsed.hostname:
        return {
            "type": "website_url",
            "url": candidate,
            "scheme": parsed.scheme.lower(),
            "domain": parsed.hostname.lower(),
            "path": parsed.path
        }

    # 3. Check for other URL-like content
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", content):
        return {
            "type": "other_uri",
            "content": content
        }

    # 4. Other QR text
    return {
        "type": "text",
        "content": content
    }


if __name__ == "__main__":

    sample_urls = [
        "https://www.thegreatcourses.com/",
        "http://shawn1allen.github.io/Netflix-Clone/",
        "upi://pay?pa=shop@upi&pn=Test%20Shop&am=100&cu=INR",
        "Hello UPI Shield"
    ]

    for item in sample_urls:
        print("\nInput:", item)
        print("Analysis:", analyze_content(item))
