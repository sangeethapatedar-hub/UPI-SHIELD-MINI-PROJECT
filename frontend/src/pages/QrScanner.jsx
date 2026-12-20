import { useEffect, useState } from "react";
import { ImagePlus, QrCode, ScanLine, ShieldAlert } from "lucide-react";
import { scanQr, getApiError } from "../services/api.js";
import { ClassificationBadge, DataValue, LoadingButton, Notice, PageHeader, RiskBadge, SectionTitle } from "../components/Shared.jsx";

function formatShapScore(value, units) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return "Not returned";
  }
  return `${Number(value).toFixed(1)} ${units}`;
}

function UpiShapBreakdown({ explanation }) {
  const units = explanation.feature_units || "units not returned";
  const features = explanation.all_features || explanation.top_features || [];
  const maxMagnitude = Math.max(
    ...features.map((feature) => Math.abs(Number(feature.shap_value) || 0)),
    0.000001,
  );

  return (
    <>
      <div className="shap-score-summary">
        <DataValue label="SHAP baseline" value={formatShapScore(explanation.baseline, units)} />
        <DataValue label="Explained score" value={formatShapScore(explanation.output_value, units)} />
      </div>
      <div className="shap-reading-note">
        These are contributions to the UPI rule-based risk score, not an identity check. A zero contribution means that feature did not change this score; it does not verify the recipient.
      </div>
      {features.length ? (
        <div className="upi-shap-list" aria-label="UPI SHAP feature contributions">
          {features.map((feature) => {
            const rawValue = feature.shap_value;
            const value = rawValue === null || rawValue === undefined
              ? Number.NaN
              : Number(rawValue);
            const magnitude = Number.isFinite(value) ? Math.abs(value) : 0;
            const indicatorState = feature.actual_value === true
              ? "Present"
              : feature.actual_value === false
                ? "Not present"
                : "Not returned";

            return (
              <article className="upi-shap-feature" key={feature.feature}>
                <div className="upi-shap-heading">
                  <div className="upi-shap-name">
                    <strong>{feature.label || feature.feature}</strong>
                    <span>Indicator: {indicatorState}</span>
                  </div>
                  <span className={`upi-shap-direction${value > 0 ? " increases" : ""}`}>
                    {feature.direction || "Direction not returned"}
                  </span>
                </div>
                <p>{feature.explanation || "No feature explanation was returned."}</p>
                <div className="upi-shap-value-row">
                  <div className="feature-bar" aria-hidden="true">
                    <i
                      className={value > 0 ? "negative-impact" : value < 0 ? "positive-impact" : "no-impact"}
                      style={{ width: `${(magnitude / maxMagnitude) * 100}%` }}
                    />
                  </div>
                  <code>{value > 0 ? "+" : ""}{formatShapScore(rawValue, units)}</code>
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <p className="empty-note">No SHAP feature contributions were returned.</p>
      )}
    </>
  );
}

function QrResult({ result }) {
  const extracted = result.extracted_content || {};
  const upi = result.upi_analysis || {};
  const risk = result.risk_assessment || {};
  const urlAnalysis = result.url_analysis || {};
  const explanation = result.shap_explanation || urlAnalysis.shap_explanation;
  const upiSummary = result.qr_type === "upi_payment"
    ? [
      upi.payee_name && `Payee: ${upi.payee_name}`,
      upi.upi_id && `UPI ID: ${upi.upi_id}`,
    ].filter(Boolean).join(" · ")
    : "";
  const content = extracted.url || extracted.uri || extracted.content || urlAnalysis.url || upiSummary;

  return (
    <div className="result-stack">
      <section className="result-banner">
        <div className="result-symbol"><ShieldAlert size={20} /></div>
        <div className="result-main">
          <span className="result-kicker">QR PAYLOAD ANALYSIS · {String(result.qr_type || "UNKNOWN").replaceAll("_", " ").toUpperCase()}</span>
          <h2>{result.prediction || "Classification not returned"}</h2>
          <p className="result-target break-all">{content || "The backend did not return a decoded payload."}</p>
        </div>
        <div className="result-tags"><ClassificationBadge classification={result.prediction} /><RiskBadge level={risk.risk_level} /></div>
      </section>

      <section className="panel result-panel">
        <SectionTitle title="QR analysis" description="Decoded content and assessment returned by the QR pipeline." />
        <div className="data-grid three">
          <DataValue label="Decoded type" value={String(extracted.type || result.qr_type || "Not returned").replaceAll("_", " ")} />
          <DataValue label="Risk score" value={risk.risk_score === null || risk.risk_score === undefined ? "Not assessed" : `${risk.risk_score} / 100`} />
          <DataValue label="Risk category" value={risk.risk_level || "Not assessed"} />
        </div>
        {result.qr_type === "upi_payment" && (
          <div className="upi-data">
            <SectionTitle title="UPI payment details" />
            <div className="data-grid three">
              <DataValue label="Payee" value={upi.payee_name || "Not provided"} />
              <DataValue label="UPI ID" value={upi.upi_id || "Not provided"} />
              <DataValue label="Amount" value={[upi.amount, upi.currency].filter(Boolean).join(" ") || "Not specified"} />
              {upi.transaction_note && <DataValue label="Transaction note" value={upi.transaction_note} />}
              {upi.validation && Object.entries(upi.validation).map(([key, value]) => <DataValue key={key} label={key.replaceAll("_", " ")} value={value === true ? "Yes" : value === false ? "No" : String(value)} />)}
            </div>
          </div>
        )}
        {risk.recommendation && <div className="recommendation"><strong>Recommendation</strong><span>{risk.recommendation}</span></div>}
      </section>

      {risk.reasons?.length > 0 && <section className="panel result-panel"><SectionTitle title="Risk reasons" /><ul className="indicator-list">{risk.reasons.map((reason, index) => <li key={`${index}-${reason}`}><span className="indicator-mark"><ScanLine size={13} /></span>{reason}</li>)}</ul></section>}
      {explanation && (
        <section className="panel result-panel">
          <SectionTitle
            title="SHAP explanation"
            description={result.qr_type === "upi_payment"
              ? "A feature-by-feature breakdown of the UPI risk score."
              : "CatBoost feature contributions; this does not explain URLNet or the hybrid ensemble."}
          />
          {explanation.error ? (
            <Notice>{explanation.error}</Notice>
          ) : result.qr_type === "upi_payment" ? (
            <UpiShapBreakdown explanation={explanation} />
          ) : explanation.top_features?.length ? (
            <div className="feature-list">
              {explanation.top_features.map((feature) => (
                <div className="feature-item" key={feature.feature}>
                  <div className="feature-description">
                    <strong>{feature.label || feature.feature}</strong>
                    <span>{feature.explanation}</span>
                  </div>
                  <div className="feature-bar">
                    <i
                      className={feature.shap_value >= 0 ? "negative-impact" : "positive-impact"}
                      style={{ width: `${Math.max(3, Math.min(100, Math.abs(feature.shap_value) * 100))}%` }}
                    />
                  </div>
                  <code>{Number(feature.shap_value).toFixed(4)}</code>
                </div>
              ))}
            </div>
          ) : (
            <p className="empty-note">No SHAP contributions were returned.</p>
          )}
        </section>
      )}
      {!explanation && <Notice>The QR response did not include an explanation. The result above is the backend's classification only.</Notice>}
    </div>
  );
}

export default function QrScanner({ onScan }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return undefined;
    }
    const objectUrl = URL.createObjectURL(file);
    setPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  function chooseFile(event) {
    const selected = event.target.files?.[0] || null;
    setResult(null);
    setError("");
    const supportedImage = selected && (
      ["image/png", "image/jpeg"].includes(selected.type) ||
      /\.(png|jpe?g)$/i.test(selected.name)
    );
    if (selected && !supportedImage) {
      setFile(null);
      setError("Choose a PNG, JPG, or JPEG image.");
      event.target.value = "";
      return;
    }
    setFile(selected);
  }

  async function submit(event) {
    event.preventDefault();
    if (!file) {
      setError("Select a QR image before scanning.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const data = await scanQr(file);
      setResult(data);
      onScan("QR", file.name, data);
    } catch (requestError) {
      setError(getApiError(requestError));
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <PageHeader eyebrow="DETECTION TOOLS / QR" title="QR code analysis" description="Decode a QR image and assess supported URLs or UPI payment payloads." />
      <section className="panel scanner-panel">
        <form onSubmit={submit}>
          <label className="field-label" htmlFor="qr-file">QR image <span className="label-quiet">PNG, JPG, JPEG</span></label>
          <label className={`upload-zone${preview ? " has-preview" : ""}`} htmlFor="qr-file">
            {preview ? <img className="qr-preview" src={preview} alt="Selected QR code preview" /> : <span className="upload-icon"><ImagePlus size={22} /></span>}
            <span className="upload-copy"><strong>{file ? file.name : "Choose a QR image to upload"}</strong><small>{file ? `${(file.size / 1024).toFixed(1)} KB · preview ready` : "Select a PNG, JPG, or JPEG image to preview."}</small></span>
            <span className="button button-secondary">Browse files</span>
            <input id="qr-file" type="file" accept="image/png,image/jpeg,.png,.jpg,.jpeg" onChange={chooseFile} />
          </label>
          <div className="form-actions"><span className="field-hint">Image contents are sent to the existing /scan-qr endpoint for decoding and risk analysis.</span><LoadingButton loading={loading} type="submit" disabled={!file}><QrCode size={15} /> Scan QR</LoadingButton></div>
        </form>
      </section>
      {error && <Notice kind="error">{error}</Notice>}
      {loading && <div className="loading-panel"><span className="loading-indicator" /><div><strong>Scanning QR code</strong><span>Decoding image and evaluating its payload with the backend pipeline.</span></div></div>}
      {result && <QrResult result={result} />}
    </>
  );
}
