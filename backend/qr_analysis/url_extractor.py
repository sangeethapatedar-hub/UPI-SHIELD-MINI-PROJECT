from urllib.parse import urlparse, parse_qs
import re


_BARE_DOMAIN_URL_RE = re.compile(
    r"^(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"([A-Za-z]{2,24})(?::\d{1,5})?(?:[/?#].*)?$"
)

_NON_WEB_FILE_EXTENSIONS = {
    "apk", "bmp", "csv", "doc", "docx", "exe", "gif", "gz",
    "jpeg", "jpg", "js", "json", "md", "mp3", "mp4", "pdf",
    "png", "py", "rar", "svg", "tar", "txt", "webp", "xls",
    "xlsx", "xml", "zip",
}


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

        upi_id = params.get("pa", [None])[0]
        payee_name = params.get("pn", [None])[0]
        amount = params.get("am", [None])[0]
        currency = params.get("cu", [None])[0]
        transaction_note = params.get("tn", [None])[0]

        # Validate UPI ID format
        upi_id_valid = bool(
            upi_id and re.fullmatch(
                r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+",
                upi_id
            )
        )

        # Validate amount
        amount_valid = False

        if amount is not None:
            try:
                amount_valid = (
                    float(amount) > 0
                    and float(amount) < float("inf")
                )
            except (ValueError, OverflowError):
                amount_valid = False

        return {
            "type": "upi_payment",
            "upi_id": upi_id,
            "payee_name": payee_name,
            "amount": amount,
            "currency": currency,
            "transaction_note": transaction_note,
            "validation": {
                "upi_id_present": upi_id is not None,
                "upi_id_valid_format": upi_id_valid,
                "payee_name_present": bool(payee_name),
                "amount_present": amount is not None,
                "amount_valid": amount_valid,
                "currency_supported": (
                    currency in (None, "INR")
                )
            }
        }

    # Normalize www and bare-domain URLs (e.g. google.com or google.com/login)
    if content.lower().startswith("www."):
        content = "https://" + content
    elif "://" not in content and not any(ch.isspace() for ch in content):
        domain_match = _BARE_DOMAIN_URL_RE.fullmatch(content)
        if domain_match and domain_match.group(1).lower() not in _NON_WEB_FILE_EXTENSIONS:
            content = "https://" + content

    # Handle website URLs
    parsed = urlparse(content)

    if parsed.scheme.lower() in ("http", "https") and parsed.hostname:

        return {
            "type": "website_url",
            "url": content,
            "scheme": parsed.scheme.lower(),
            "domain": parsed.hostname.lower(),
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
