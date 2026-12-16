
import os
import requests
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit


FEED_URL = (
    "https://raw.githubusercontent.com/"
    "openphish/public_feed/refs/heads/main/feed.txt"
)

CACHE_DIR = "backend/threat_intelligence/cache"
CACHE_FILE = os.path.join(CACHE_DIR, "openphish_feed.txt")


def normalize_url(url):
    try:
        url = url.strip()
        parsed = urlsplit(url)

        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower()

        if scheme not in ("http", "https") or not hostname:
            return None

        port = parsed.port

        if port is not None:
            if not (
                (scheme == "http" and port == 80)
                or (scheme == "https" and port == 443)
            ):
                hostname = f"{hostname}:{port}"

        path = parsed.path or "/"

        return urlunsplit((
            scheme,
            hostname,
            path,
            parsed.query,
            ""
        ))

    except (ValueError, AttributeError):
        return None


def download_feed():

    os.makedirs(CACHE_DIR, exist_ok=True)

    headers = {
        "User-Agent": "UPI-Shield-Academic-Research/1.0"
    }

    try:
        print("Connecting to OpenPhish feed...")

        response = requests.get(
            FEED_URL,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()

        urls = [
            normalize_url(line)
            for line in response.text.splitlines()
            if normalize_url(line)
        ]

        if not urls:
            raise ValueError("Feed returned no valid URLs.")

        with open(CACHE_FILE, "w", encoding="utf-8") as file:
            file.write("\n".join(urls))

        print("Feed downloaded successfully.")
        print("Total phishing URLs:", len(urls))
        print(
            "Downloaded at:",
            datetime.now(timezone.utc).isoformat()
        )

        return urls

    except requests.RequestException as error:
        print("Feed download failed:", error)
        return None

    except ValueError as error:
        print("Feed validation failed:", error)
        return None


def check_phishing_url(url):

    if not os.path.exists(CACHE_FILE):
        return {
            "matched": False,
            "status": "FEED_UNAVAILABLE"
        }

    submitted_url = normalize_url(url)

    if submitted_url is None:
        return {
            "matched": False,
            "status": "INVALID_URL"
        }

    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            known_urls = {
                normalize_url(line)
                for line in file
                if normalize_url(line)
            }

        if submitted_url in known_urls:
            return {
                "matched": True,
                "status": "KNOWN_PHISHING",
                "source": "OpenPhish"
            }

        return {
            "matched": False,
            "status": "NOT_FOUND",
            "source": "OpenPhish"
        }

    except OSError as error:
        return {
            "matched": False,
            "status": "FEED_UNAVAILABLE",
            "error": str(error)
        }


if __name__ == "__main__":
    download_feed()
