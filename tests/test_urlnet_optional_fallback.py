import numpy as np
import pandas as pd

from backend.qr_analysis import url_classifier
from backend.qr_analysis.url_classifier import HybridURLClassifier


class _CatBoost:
    classes_ = [0, 1]

    def predict_proba(self, _pool):
        return np.array([[0.8, 0.2]])


class _LexicalBundle:
    def transform_scores(self, _texts):
        return {}


def test_missing_urlnet_uses_catboost_probability_without_fabricating_score(
    monkeypatch,
):
    classifier = HybridURLClassifier.__new__(HybridURLClassifier)
    classifier.urlnet = None
    classifier.urlnet_threshold = 0.5
    classifier.cat_threshold = 0.5
    classifier.ensemble_threshold = 0.47
    classifier.cat_weight = 0.8
    classifier.urlnet_weight = 0.2
    classifier.catboost = _CatBoost()
    classifier.phishing_index = 0
    classifier.lexical_bundle = _LexicalBundle()
    classifier.feature_names = ["signal"]
    classifier.cat_features = []
    classifier.explain_catboost = lambda _pool, _features: {}

    monkeypatch.setattr(
        url_classifier,
        "extract_base_rows_and_texts",
        lambda _urls: (
            pd.DataFrame({"signal": [1]}),
            {"valid_v2": [True]},
        ),
    )
    monkeypatch.setattr(url_classifier, "Pool", lambda *_args, **_kwargs: object())

    result = classifier.predict("https://example.com")

    assert result["classification"] == "PHISHING"
    assert result["phishing_probability"] == 80.0
    assert result["catboost_probability"] == 80.0
    assert result["urlnet_probability"] is None
    assert result["urlnet_flag"] is None
    assert result["urlnet_available"] is False
    assert result["detection_reason"] == "CatBoost flagged the URL"
