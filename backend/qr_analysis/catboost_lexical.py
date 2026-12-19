"""Feature and lexical-signal builder for the CatBoost v3 URL classifier."""

import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from backend.qr_analysis.url_features_v2 import (
    FEATURE_NAMES as V2_FEATURE_NAMES,
    _default_registrable_domain_lookup,
    extract_url_features,
)


SUSPICIOUS_TLDS = frozenset({
    "xyz", "top", "sbs", "club", "icu", "buzz", "cfd", "cyou", "shop",
    "click", "live", "online", "site", "tk", "ml", "ga", "cf", "gq",
    "cc", "pw", "ws", "info", "biz", "vip", "win", "loan", "work",
    "bar", "rest", "monster", "cam",
})

FREE_HOST_SUFFIXES = frozenset({
    "webflow.io", "r2.dev", "duckdns.org", "pages.dev", "workers.dev",
    "vercel.app", "netlify.app", "firebaseapp.com", "web.app",
    "gitbook.io", "godaddysites.com", "filesusr.com", "weebly.com",
    "weeblysite.com", "blogspot.com", "blogspot.co.il", "herokuapp.com",
    "appspot.com", "github.io", "gitlab.io", "ddns.net", "no-ip.org",
    "serveo.net", "ngrok.io", "trycloudflare.com", "ipfs.io", "dweb.link",
    "wixsite.com", "carrd.co", "glitch.me", "replit.app", "onrender.com",
})

# Suffixes whose brand name also exists as a major legitimate .com platform
_BRAND_SHARED_HOST_SUFFIXES = frozenset({"github.io", "gitlab.io"})

BRAND_WORDS = frozenset({
    "paypal", "apple", "microsoft", "office", "outlook", "google",
    "amazon", "netflix", "facebook", "instagram", "whatsapp", "metamask",
    "coinbase", "binance", "trustwallet", "ledger", "trezor", "chase",
    "wellsfargo", "bankofamerica", "citibank", "hsbc", "barclays",
    "sbi", "hdfc", "icici", "axis", "paytm", "phonepe", "gpay", "npci",
    "fedex", "dhl", "usps", "ups", "steam", "discord", "telegram",
    "roblox", "adobe", "dropbox", "docusign",
})

CAT_FEATURES = ("tld", "public_suffix")

LEXICAL_FEATURE_NAMES = (
    "lex_url_score",
    "lex_host_score",
    "lex_subdom_score",
    "lex_path_score",
)


def canonicalize_for_features(url: str) -> str:
    value = str(url).strip()
    if not value:
        return ""
    if "://" not in value:
        value = "https://" + value
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").rstrip(".").lower()
        if not scheme or not hostname:
            return value
        port = parsed.port
        host = f"[{hostname}]" if ":" in hostname else hostname
        if port is not None and not (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        ):
            host = f"{host}:{port}"
        userinfo = (
            parsed.netloc.rsplit("@", 1)[0] + "@"
            if "@" in parsed.netloc
            else ""
        )
        return urlunsplit((
            scheme,
            userinfo + host,
            parsed.path or "/",
            parsed.query,
            parsed.fragment,
        ))
    except ValueError:
        return value


def create_lexical_vectorizers():
    return {
        "url": HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=2**19,
            alternate_sign=False,
            dtype=np.float32,
        ),
        "host": HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=2**18,
            alternate_sign=False,
            dtype=np.float32,
        ),
        "subdom": HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=2**18,
            alternate_sign=False,
            dtype=np.float32,
        ),
        "path": HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=2**18,
            alternate_sign=False,
            dtype=np.float32,
        ),
    }


def extract_base_rows_and_texts(urls: list[str]):
    lookup = _default_registrable_domain_lookup()
    rows = []
    lex_urls = []
    lex_hosts = []
    lex_subdoms = []
    lex_paths = []
    valid_v2 = []

    for url in urls:
        canonical = canonicalize_for_features(url)
        try:
            feats = extract_url_features(canonical)
            valid_v2.append(True)
        except ValueError:
            feats = {k: 0 for k in V2_FEATURE_NAMES}
            valid_v2.append(False)

        parsed = urlsplit(canonical if "://" in canonical else "https://" + canonical)
        host = (parsed.hostname or "").lower().rstrip(".")
        rd = lookup(host) or ""
        tld = host.rsplit(".", 1)[-1] if "." in host else "none"
        suffix = rd.split(".", 1)[1] if rd and "." in rd else tld
        sub = host[:-(len(rd) + 1)] if rd and host.endswith("." + rd) else ""
        dom_name = (
            rd.split(".", 1)[0]
            if rd and "." in rd
            else (host.split(".")[0] if host else "")
        )
        sub_dom = (sub + "." + dom_name).strip(".") if sub else dom_name

        sub_toks = re.findall(r"[a-z0-9]+", sub)
        dom_toks = re.findall(r"[a-z0-9]+", dom_name)
        path_toks = re.findall(r"[a-z0-9]+", parsed.path.lower())
        query_toks = re.findall(r"[a-z0-9]+", parsed.query.lower())

        is_free = int(
            suffix in FREE_HOST_SUFFIXES
            or any(host.endswith("." + s) for s in FREE_HOST_SUFFIXES)
        )

        pq = (parsed.path + ("?" + parsed.query if parsed.query else "")).lower()
        if suffix in _BRAND_SHARED_HOST_SUFFIXES and host.endswith(suffix):
            prefix = host[:-len(suffix)].rstrip(".")
            masked_suffix = "suf_" + suffix.replace(".", "_")
            lex_host = f"{prefix}.{masked_suffix}".strip(".")
            lex_url = f"{parsed.scheme}://{lex_host}{pq or '/'}"
        else:
            lex_host = host
            lex_url = canonical.lower()

        row = dict(feats)
        row["tld"] = tld
        row["public_suffix"] = suffix
        row["is_suspicious_tld"] = int(tld in SUSPICIOUS_TLDS)
        row["is_free_hosting"] = is_free
        row["double_hyphen_host"] = int("--" in host)
        row["sub_len"] = len(sub)
        row["dom_len"] = len(dom_name)
        row["sub_token_count"] = len(sub_toks)
        row["dom_token_count"] = len(dom_toks)
        row["path_token_count"] = len(path_toks)
        row["max_path_token_len"] = max((len(t) for t in path_toks), default=0)
        row["hex_or_hash_in_path"] = int(
            any(
                len(t) >= 20 and any(c.isdigit() for c in t)
                for t in path_toks + query_toks
            )
        )
        row["brand_in_sub_not_dom"] = int(
            any(b in sub_toks for b in BRAND_WORDS) and dom_name not in BRAND_WORDS
        )
        row["brand_in_path_not_dom"] = int(
            any(b in path_toks for b in BRAND_WORDS) and dom_name not in BRAND_WORDS
        )

        rows.append(row)
        lex_urls.append(lex_url)
        lex_hosts.append(lex_host)
        lex_subdoms.append(sub_dom or host)
        lex_paths.append(pq)

    return pd.DataFrame(rows), {
        "url": lex_urls,
        "host": lex_hosts,
        "subdom": lex_subdoms,
        "path": lex_paths,
        "valid_v2": valid_v2,
    }


class LexicalScorerBundle:
    """Lightweight char-ngram SGD lexical scorer bundle for CatBoost v3."""

    def __init__(self, models: dict):
        self.models = models
        self.vectorizers = create_lexical_vectorizers()

    def transform_scores(self, text_dict: dict) -> dict[str, np.ndarray]:
        return {
            f"lex_{key}_score": self.models[key]
            .predict_proba(self.vectorizers[key].transform(text_dict[key]))[:, 1]
            .astype(np.float32)
            for key in ("url", "host", "subdom", "path")
        }

    def save(self, path: Path | str):
        compact = {}
        for key, clf in self.models.items():
            clf.coef_ = clf.coef_.astype(np.float32)
            clf.intercept_ = clf.intercept_.astype(np.float32)
            compact[key] = clf
        joblib.dump(compact, path, compress=3)

    @classmethod
    def load(cls, path: Path | str) -> "LexicalScorerBundle":
        models = joblib.load(path)
        return cls(models)
