
def assess_url_risk(prediction):
    """
    Generate a risk assessment from the hybrid URL classifier.
    This score is a project-level heuristic, not a calibrated
    probability of fraud.
    """

    phishing_probability = float(
        prediction.get("phishing_probability", 0)
    )

    autoencoder_flag = bool(
        prediction.get("autoencoder_flag", False)
    )

    catboost_flag = bool(
        prediction.get("catboost_flag", False)
    )

    # Use CatBoost probability as the main risk signal.
    risk_score = phishing_probability

    reasons = []

    if catboost_flag:
        reasons.append(
            "CatBoost detected phishing-like URL patterns."
        )

    if autoencoder_flag:
        risk_score += 15
        reasons.append(
            "Autoencoder detected unusual URL characteristics."
        )

    if not reasons:
        reasons.append(
            "Neither detection model flagged this URL."
        )

    risk_score = min(round(risk_score), 100)

    if risk_score >= 70:
        risk_level = "HIGH"
        recommendation = "Do not open this link."
    elif risk_score >= 30:
        risk_level = "MEDIUM"
        recommendation = "Proceed only after careful verification."
    else:
        risk_level = "LOW"
        recommendation = "No major warning detected. Stay cautious."

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "reasons": reasons,
        "recommendation": recommendation
    }
