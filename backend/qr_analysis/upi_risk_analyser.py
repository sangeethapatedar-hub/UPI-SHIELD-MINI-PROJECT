
from itertools import combinations
from math import factorial


_RISK_FEATURES = (
    {
        "feature": "upi_id_missing",
        "label": "UPI ID missing",
        "weight": 40,
        "reason": "UPI ID is missing.",
        "explanation": "The payment QR does not include a UPI ID.",
    },
    {
        "feature": "upi_id_invalid_format",
        "label": "Invalid UPI ID format",
        "weight": 40,
        "reason": "UPI ID has an invalid format.",
        "explanation": "The UPI ID does not match the expected format.",
    },
    {
        "feature": "payee_name_missing",
        "label": "Recipient name missing",
        "weight": 20,
        "reason": "Recipient name is missing.",
        "explanation": "The payment QR does not include a recipient name.",
    },
    {
        "feature": "amount_invalid",
        "label": "Invalid amount",
        "weight": 30,
        "reason": "Payment amount is invalid.",
        "explanation": "The specified payment amount is not valid.",
    },
    {
        "feature": "currency_unsupported",
        "label": "Unsupported currency",
        "weight": 20,
        "reason": "Currency is not supported.",
        "explanation": "The payment currency is not supported.",
    },
    {
        "feature": "suspicious_transaction_note",
        "label": "Suspicious transaction note",
        "weight": 15,
        "reason": "Transaction note contains potentially suspicious wording.",
        "explanation": "The transaction note contains wording commonly used to pressure or entice a payment.",
    },
)


def _risk_score(active_features):
    return min(
        sum(
            feature["weight"]
            for feature, is_active in zip(_RISK_FEATURES, active_features)
            if is_active
        ),
        100,
    )


def _explain_risk(active_features):
    feature_count = len(_RISK_FEATURES)
    contributions = []

    for feature_index, feature in enumerate(_RISK_FEATURES):
        other_indices = [
            index for index in range(feature_count) if index != feature_index
        ]
        shap_value = 0.0
        for subset_size in range(feature_count):
            weight = (
                factorial(subset_size)
                * factorial(feature_count - subset_size - 1)
                / factorial(feature_count)
            )
            for subset in combinations(other_indices, subset_size):
                coalition = [False] * feature_count
                for index in subset:
                    coalition[index] = active_features[index]
                score_without = _risk_score(coalition)
                coalition[feature_index] = active_features[feature_index]
                score_with = _risk_score(coalition)
                shap_value += weight * (score_with - score_without)

        contributions.append({
            "feature": feature["feature"],
            "label": feature["label"],
            "actual_value": bool(active_features[feature_index]),
            "shap_value": shap_value,
            "direction": (
                "Increases UPI risk score"
                if shap_value > 0
                else "No impact on UPI risk score"
            ),
            "explanation": feature["explanation"],
        })

    ranked = sorted(
        contributions,
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )
    risk_score = _risk_score(active_features)
    impactful = [
        item for item in ranked if abs(item["shap_value"]) > 1e-12
    ]
    return {
        "baseline": 0.0,
        "output_value": float(risk_score),
        "feature_units": "risk points",
        "top_features": impactful,
        "all_features": ranked,
        "error": None,
    }


def assess_upi_risk(extracted):
    validation = extracted.get("validation", {})
    upi_id_present = bool(validation.get("upi_id_present"))
    note = extracted.get("transaction_note")
    suspicious_note = bool(note and any(
        word in note.lower()
        for word in ["urgent", "verify", "reward", "prize", "refund"]
    ))
    active_features = (
        not upi_id_present,
        upi_id_present and not validation.get("upi_id_valid_format"),
        not validation.get("payee_name_present"),
        bool(
            validation.get("amount_present")
            and not validation.get("amount_valid")
        ),
        not validation.get("currency_supported"),
        suspicious_note,
    )
    risk_score = _risk_score(active_features)
    reasons = [
        feature["reason"]
        for feature, is_active in zip(_RISK_FEATURES, active_features)
        if is_active
    ]

    if risk_score >= 60:
        risk_level = "HIGH"
        recommendation = (
            "Do not proceed until the payment details are verified."
        )

    elif risk_score >= 30:
        risk_level = "MEDIUM"
        recommendation = (
            "Check the UPI ID and recipient details carefully."
        )

    else:
        risk_level = "LOW"
        recommendation = (
            "No format-related warning detected. "
            "Verify the recipient independently before paying."
        )

    if not reasons:
        reasons.append(
            "No suspicious indicators were found in the available fields."
        )

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "reasons": reasons,
        "recommendation": recommendation,
        "identity_verified": False,
        "shap_explanation": _explain_risk(active_features),
    }
