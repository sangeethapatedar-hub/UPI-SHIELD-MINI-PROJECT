import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import shap
from catboost import CatBoostClassifier, Pool

from backend.qr_analysis.catboost_lexical import (
    CAT_FEATURES,
    LexicalScorerBundle,
    extract_base_rows_and_texts,
)
ROOT = Path(__file__).resolve().parents[2]

CATBOOST_PATH = ROOT / "models" / "url_catboost_v2.cbm"
LEXICAL_BUNDLE_PATH = ROOT / "models" / "catboost_v3_lexical.joblib"
CATBOOST_METADATA_PATH = ROOT / "models" / "url_catboost_v2_features.json"
THRESHOLD_PATH = ROOT / "models" / "hybrid_thresholds_v2.json"


class HybridURLClassifier:

    def __init__(self):
        required_files = [
            CATBOOST_PATH,
            LEXICAL_BUNDLE_PATH,
            CATBOOST_METADATA_PATH,
            THRESHOLD_PATH,
        ]

        for path in required_files:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required model file not found: {path}"
                )

        self.catboost = CatBoostClassifier()
        self.catboost.load_model(str(CATBOOST_PATH))
        self.lexical_bundle = LexicalScorerBundle.load(LEXICAL_BUNDLE_PATH)

        with open(CATBOOST_METADATA_PATH, "r", encoding="utf-8") as file:
            metadata = json.load(file)
        self.feature_names = list(metadata["feature_names"])
        self.cat_features = list(metadata.get("cat_features", CAT_FEATURES))

        try:
            from backend.urlnet.predict import URLNetPredictor

            urlnet_model = ROOT / "models" / "urlnet" / "urlnet_best.pth"
            urlnet_preprocessor = ROOT / "models" / "urlnet" / "preprocessor.json"
            self.urlnet = URLNetPredictor(
                model_path=urlnet_model,
                preprocessor_path=urlnet_preprocessor,
            )
        except Exception:
            self.urlnet = None

        with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
            thresholds = json.load(file)

        self.cat_threshold = float(
            thresholds.get("catboost_phishing_threshold", 0.50)
        )
        self.urlnet_threshold = float(
            thresholds.get("urlnet_phishing_threshold", 0.50)
        )
        self.ensemble_threshold = float(
            thresholds.get("ensemble_phishing_threshold", 0.47)
        )
        self.cat_weight = float(thresholds.get("catboost_weight", 0.80))
        self.urlnet_weight = float(thresholds.get("urlnet_weight", 0.20))

        self.phishing_index = list(self.catboost.classes_).index(0)
        self._shap_explainer = None

    @property
    def shap_explainer(self):
        if self._shap_explainer is None:
            self._shap_explainer = shap.TreeExplainer(self.catboost)
        return self._shap_explainer

    @staticmethod
    def _human_feature_explanation(feature_name, feature_value):
        value = feature_value
        is_binary_one = str(value).strip().lower() in {
            "1",
            "true",
            "yes",
        }
        descriptions = {
            "is_suspicious_tld": (
                "The URL uses a suspicious top-level domain."
                if is_binary_one
                else "The top-level domain is not in the suspicious-TLD list."
            ),
            "is_free_hosting": "The URL is hosted on a free-hosting or dynamic-hosting service.",
            "double_hyphen_host": "The hostname contains an unusual double-hyphen pattern.",
            "brand_in_sub_not_dom": "A protected brand name appears in the subdomain rather than the registrable domain.",
            "brand_in_path_not_dom": "A protected brand name appears in the URL path rather than the registrable domain.",
            "hostname_is_ip": "The hostname is an IP address instead of a registered domain name.",
            "hostname_has_punycode": "The hostname uses punycode encoding.",
            "url_has_userinfo": "The URL contains user-information syntax that can obscure the real destination.",
            "scheme_is_https": (
                "The URL uses HTTPS."
                if is_binary_one
                else "The URL uses HTTP instead of HTTPS."
            ),
            "query_present": "The URL contains a query string.",
            "fragment_present": "The URL contains a fragment.",
            "hex_or_hash_in_path": "The URL path contains a hexadecimal or hash-like token.",
        }
        if feature_name in descriptions:
            return descriptions[feature_name]
        if feature_name.startswith("lex_"):
            label = feature_name.replace("lex_", "").replace("_", " ")
            return f"The {label} lexical pattern contributes to the phishing assessment."
        if "tld" in feature_name:
            return f"The top-level-domain feature is {value}."
        if "hostname" in feature_name:
            return f"The hostname feature {feature_name} has value {value}."
        if "path" in feature_name:
            return f"The URL path feature {feature_name} has value {value}."
        if "subdom" in feature_name or "sub_" in feature_name:
            return f"The subdomain feature {feature_name} has value {value}."
        return f"The {feature_name} feature has value {value}."

    def explain_catboost(self, pool, X):
        if not hasattr(pool, "num_row") or pool.num_row() != 1:
            raise ValueError("SHAP explanation requires exactly one URL.")

        try:
            raw_values = np.asarray(
                self.shap_explainer.shap_values(pool),
                dtype=float,
            )
            if raw_values.ndim == 3:
                raw_values = raw_values[0, :, self.phishing_index]
            elif raw_values.ndim == 2:
                raw_values = -raw_values[0]
                invert_binary_baseline = True
            else:
                raw_values = raw_values.reshape(-1)
                invert_binary_baseline = False
            if raw_values.ndim == 1 and "invert_binary_baseline" not in locals():
                invert_binary_baseline = False

            if raw_values.shape[0] == len(self.feature_names) + 1:
                raw_values = raw_values[:-1]
            if raw_values.shape[0] != len(self.feature_names):
                raise ValueError(
                    "SHAP contribution count does not match the CatBoost feature schema."
                )

            expected_value = getattr(
                self.shap_explainer,
                "expected_value",
                0.0,
            )
            if isinstance(expected_value, (list, np.ndarray)):
                expected_array = np.asarray(expected_value).reshape(-1)
                baseline = float(
                    expected_array[self.phishing_index]
                    if expected_array.size > self.phishing_index
                    else expected_array[0]
                )
            else:
                baseline = float(expected_value)
            if invert_binary_baseline:
                baseline = -baseline

            contributions = []
            for index, feature_name in enumerate(self.feature_names):
                feature_value = X.iloc[0][feature_name]
                if hasattr(feature_value, "item"):
                    feature_value = feature_value.item()
                shap_value = float(raw_values[index])
                if isinstance(feature_value, np.generic):
                    feature_value = feature_value.item()
                contributions.append({
                    "feature": feature_name,
                    "actual_value": feature_value,
                    "shap_value": shap_value,
                    "direction": (
                        "Increases phishing probability"
                        if shap_value >= 0
                        else "Decreases phishing probability"
                    ),
                    "explanation": self._human_feature_explanation(
                        feature_name,
                        feature_value,
                    ),
                })

            ranked = sorted(
                contributions,
                key=lambda item: abs(item["shap_value"]),
                reverse=True,
            )
            return {
                "baseline": baseline,
                "top_features": ranked[:5],
                "all_features": ranked,
                "error": None,
            }
        except Exception as error:
            return {
                "baseline": None,
                "top_features": [],
                "all_features": [],
                "error": f"SHAP explanation unavailable: {error}",
            }

    def predict(self, url):
        urlnet_available = self.urlnet is not None
        urlnet_probability = (
            self.urlnet.predict_proba(url) if urlnet_available else None
        )
        urlnet_flag = (
            urlnet_probability >= self.urlnet_threshold
            if urlnet_available
            else None
        )

        X, texts = extract_base_rows_and_texts([url])
        valid_v2 = bool(texts["valid_v2"][0])

        for col, vals in self.lexical_bundle.transform_scores(texts).items():
            X[col] = vals
        X = X[self.feature_names]

        pool = Pool(X, cat_features=self.cat_features)
        probabilities = self.catboost.predict_proba(pool)
        catboost_probability = float(probabilities[0][self.phishing_index])
        catboost_flag = catboost_probability >= self.cat_threshold
        shap_explanation = self.explain_catboost(pool, X)

        if urlnet_available:
            ensemble_probability = (
                self.cat_weight * catboost_probability
                + self.urlnet_weight * urlnet_probability
            )
            is_phishing = ensemble_probability >= self.ensemble_threshold
        else:
            ensemble_probability = catboost_probability
            is_phishing = catboost_flag

        flagged_models = []
        if catboost_flag:
            flagged_models.append("CatBoost")
        if urlnet_flag:
            flagged_models.append("URLNet")

        if not valid_v2:
            if not urlnet_available:
                detection_reason = (
                    "CatBoost flagged a malformed URL hostname"
                    if is_phishing
                    else "Malformed URL hostname detected; URLNet is unavailable"
                )
            else:
                detection_reason = (
                    "CatBoost and URLNet flagged a malformed URL hostname"
                    if is_phishing
                    else "Malformed URL hostname detected"
                )
        elif not urlnet_available:
            detection_reason = (
                "CatBoost flagged the URL"
                if catboost_flag
                else "CatBoost did not flag the URL; URLNet is unavailable"
            )
        elif not flagged_models:
            detection_reason = "No model flagged the URL"
        elif len(flagged_models) == 2:
            detection_reason = "Both CatBoost and URLNet flagged the URL"
        else:
            detection_reason = flagged_models[0] + " flagged the URL"

        result = {
            "url": url,
            "classification": "PHISHING" if is_phishing else "LEGITIMATE",
            "phishing_probability": round(ensemble_probability * 100, 2),
            "catboost_probability": round(catboost_probability * 100, 2),
            "urlnet_probability": (
                round(urlnet_probability * 100, 2)
                if urlnet_available
                else None
            ),
            "catboost_flag": bool(catboost_flag),
            "urlnet_flag": bool(urlnet_flag) if urlnet_available else None,
            "urlnet_available": urlnet_available,
            "detection_reason": detection_reason,
            "shap_explanation": shap_explanation,
        }
        if not valid_v2:
            result["malformed_hostname_error"] = (
                "URL hostname failed strict DNS/IDNA validation."
            )
        return result


if __name__ == "__main__":
    from backend.qr_analysis.risk_analyser import assess_url_risk

    classifier = HybridURLClassifier()
    test_url = input("Enter URL to analyze: ").strip()
    result = classifier.predict(test_url)
    risk = assess_url_risk(result)
    risk["prediction"] = result["classification"].title()

    print("\n========== HYBRID URL ANALYSIS ==========")
    for key, value in result.items():
        if key == "shap_explanation":
            continue
        print(f"{key}: {value}")
    print("SHAP - Why was this URL "
          + ("flagged?" if result["classification"] == "PHISHING"
             else "considered legitimate?"))
    shap_result = result.get("shap_explanation") or {}
    for item in shap_result.get("top_features", []):
        print(
            f"  - {item['feature']} = {item['actual_value']}: "
            f"{item['shap_value']:+.6f} ({item['direction']})"
        )
    print("\n========== RISK ANALYSIS ==========")
    for key, value in risk.items():
        print(f"{key}: {value}")
    print("=========================================")
