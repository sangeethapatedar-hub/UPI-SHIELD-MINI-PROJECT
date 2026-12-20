function getClassification(type, result) {
  if (type === "SMS" || type === "QR") return result.prediction || "Unassessed";
  return (
    result.url_analysis?.classification ||
    result.prediction?.classification ||
    "Unassessed"
  );
}

function getSummary(type, input, result) {
  if (type === "QR") {
    const extracted = result.extracted_content || {};
    return (
      result.url_analysis?.url ||
      extracted.url ||
      extracted.content ||
      result.upi_analysis?.upi_id ||
      "QR payload analyzed"
    );
  }
  return input;
}

export function createScanRecord(type, input, result) {
  const risk = result.risk_assessment || {};
  const timestamp = new Date();
  return {
    id: `session-${timestamp.getTime()}-${Math.random().toString(36).slice(2, 7)}`,
    type,
    inputSummary: getSummary(type, input, result),
    classification: getClassification(type, result),
    riskScore: Number.isFinite(risk.risk_score) ? risk.risk_score : null,
    riskLevel: risk.risk_level || null,
    timestamp: timestamp.toISOString(),
    qrType: result.qr_type || null,
    result,
  };
}

export function getRiskAssessment(result) {
  return result.risk_assessment || {};
}

export function getUrlAnalysis(result) {
  return result.url_analysis || result.prediction || {};
}

export function isUrlScan(scan) {
  return scan.type === "URL" || (scan.type === "QR" && scan.qrType === "website_url");
}

export function displayClassification(classification) {
  return classification || "Unassessed";
}
