
def assess_upi_risk(extracted):

    validation = extracted.get("validation", {})

    risk_score = 0
    reasons = []

    # 1. Check UPI ID
    if not validation.get("upi_id_present"):
        risk_score += 40
        reasons.append("UPI ID is missing.")

    elif not validation.get("upi_id_valid_format"):
        risk_score += 40
        reasons.append("UPI ID has an invalid format.")

    # 2. Check recipient name
    if not validation.get("payee_name_present"):
        risk_score += 20
        reasons.append("Recipient name is missing.")

    # 3. Check amount
    if validation.get("amount_present") and not validation.get("amount_valid"):
        risk_score += 30
        reasons.append("Payment amount is invalid.")

    # 4. Check currency
    if not validation.get("currency_supported"):
        risk_score += 20
        reasons.append("Currency is not supported.")

    # 5. Check transaction note
    note = extracted.get("transaction_note")

    if note and any(
        word in note.lower()
        for word in ["urgent", "verify", "reward", "prize", "refund"]
    ):
        risk_score += 15
        reasons.append(
            "Transaction note contains potentially suspicious wording."
        )

    risk_score = min(risk_score, 100)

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
        "identity_verified": False
    }
