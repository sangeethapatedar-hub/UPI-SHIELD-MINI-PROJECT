
from urllib.parse import urlparse, parse_qs


def analyze_content(content):

    content = str(content).strip().replace("\u00a0", " ")

    if not content:
        return {
            "type": "empty",
            "message": "No content found"
        }

    # Handle UPI payment QR codes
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

    # Normalize www URLs
    if content.lower().startswith("www."):
        content = "https://" + content

    # Handle website URLs
    parsed = urlparse(content)

    if parsed.scheme.lower() in ("http", "https") and parsed.hostname:

        return {
            "type": "website_url",
            "url": content,
            "scheme": parsed.scheme,
            "domain": parsed.hostname,
            "path": parsed.path
        }

    # Handle other URI schemes
    if parsed.scheme:
        return {
            "type": "other_uri",
            "uri": content,
            "scheme": parsed.scheme
        }

    # Handle ordinary text
    return {
        "type": "text",
        "content": content
    }
