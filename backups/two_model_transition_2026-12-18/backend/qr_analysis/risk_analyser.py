def assess_url_risk(prediction):
    """
    Generate a risk assessment from the hybrid URL classifier.
    This score is a project-level heuristic, not a calibrated
    probability of fraud.
    """

    phishing_probability = float(
        prediction.get("phishing_probability", 0)
    )
    autoencoder_flag = bool(prediction.get("autoencoder_flag", False))
    catboost_flag = bool(prediction.get("catboost_flag", False))
    urlnet_flag = bool(prediction.get("urlnet_flag", False))

    risk_score = phishing_probability
    reasons = []

    if catboost_flag:
        reasons.append("CatBoost detected phishing-like URL structure.")

    if urlnet_flag:
        reasons.append("URLNet detected phishing-like character/token patterns.")

    if autoencoder_flag:
        risk_score += 15
        if prediction.get("malformed_hostname_error"):
            reasons.append("URL hostname failed strict DNS/IDNA validation.")
        else:
            reasons.append("Autoencoder detected unusual URL characteristics.")

    if not reasons:
        reasons.append("No detection model flagged this URL.")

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
        "recommendation": recommendation,
    }
