import { useState } from "react";
import { ArrowUpRight, Braces, ExternalLink, Info, ShieldAlert } from "lucide-react";
import { analyzeUrl, getApiError } from "../services/api.js";
import { getUrlAnalysis } from "../utils/scanHistory.js";
import { ClassificationBadge, DataValue, LoadingButton, Notice, PageHeader, RiskBadge, SectionTitle, formatPercent } from "../components/Shared.jsx";

function UrlResult({ result }) {
  const analysis = getUrlAnalysis(result);
  const risk = result.risk_assessment || {};
  const explanation = analysis.shap_explanation || result.shap_explanation;
  const features = explanation?.top_features || [];
  const reasons = risk.reasons || [];

  return (
    <div className="result-stack">
      <section className="result-banner">
        <div className="result-symbol"><ShieldAlert size={20} /></div>
        <div className="result-main">
          <span className="result-kicker">HYBRID URL ANALYSIS</span>
          <h2>{analysis.classification || "Classification not returned"}</h2>
          <p className="result-target break-all">{result.url || analysis.url}</p>
        </div>
        <div className="result-tags"><ClassificationBadge classification={analysis.classification} /><RiskBadge level={risk.risk_level} /></div>
      </section>

      <section className="panel result-panel">
        <SectionTitle title="Analysis summary" description="Prediction and risk values returned by the URL pipeline." />
        <div className="data-grid four">
          <DataValue label="Hybrid phishing probability" value={formatPercent(analysis.phishing_probability)} />
          <DataValue label="Risk score" value={risk.risk_score === undefined || risk.risk_score === null ? "Not returned" : `${risk.risk_score} / 100`} note="Project risk score, not a calibrated fraud probability" />
          <DataValue label="CatBoost probability" value={formatPercent(analysis.catboost_probability)} />
          <DataValue label="URLNet probability" value={formatPercent(analysis.urlnet_probability)} />
        </div>
        <div className="explanation-row">
          <span><Info size={15} /> Model decision</span>
          <p>{analysis.detection_reason || "No decision rationale returned."}</p>
        </div>
        {risk.recommendation && <div className="recommendation"><strong>Recommendation</strong><span>{risk.recommendation}</span></div>}
      </section>

      <section className="panel result-panel">
        <SectionTitle title="Risk indicators" description="Reasons reported by the backend risk assessor." />
        {reasons.length ? <ul className="indicator-list">{reasons.map((reason, index) => <li key={`${reason}-${index}`}><span className="indicator-mark"><ArrowUpRight size={13} /></span>{reason}</li>)}</ul> : <p className="empty-note">No risk reasons were returned.</p>}
      </section>

      {explanation && (
        <section className="panel result-panel">
          <SectionTitle title="SHAP explanation" description="Feature contributions explain the CatBoost component only, not the URLNet model or hybrid ensemble." />
          {explanation.error ? <Notice kind="info">{explanation.error}</Notice> : features.length ? (
            <div className="feature-list">{features.map((feature) => {
              const magnitude = Math.abs(Number(feature.shap_value) || 0);
              const maxMagnitude = Math.max(...features.map((item) => Math.abs(Number(item.shap_value) || 0)), 0.000001);
              return <div className="feature-item" key={feature.feature}>
                <div className="feature-description"><strong>{feature.label || feature.feature}</strong><span>{feature.explanation || `Observed value: ${feature.actual_value ?? "not provided"}`}</span></div>
                <div className="feature-bar"><i className={feature.shap_value >= 0 ? "negative-impact" : "positive-impact"} style={{ width: `${Math.max(3, (magnitude / maxMagnitude) * 100)}%` }} /></div>
                <code className={feature.shap_value >= 0 ? "negative-value" : "positive-value"}>{Number(feature.shap_value) >= 0 ? "+" : ""}{Number(feature.shap_value).toFixed(4)}</code>
              </div>;
            })}</div>
          ) : <p className="empty-note">No SHAP contributions were returned for this result.</p>}
          {result.shap_summary?.length > 0 && <ul className="summary-list">{result.shap_summary.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul>}
        </section>
      )}
      {!explanation && <Notice>The backend did not include a SHAP explanation in this response. LIME is not implemented by the current API.</Notice>}
      {result.threat_intelligence && <section className="panel compact-panel"><span className="compact-label"><ExternalLink size={14} /> OpenPhish threat intelligence</span><strong>{result.threat_intelligence.status || "No status returned"}</strong>{result.threat_intelligence.detail && <span>{result.threat_intelligence.detail}</span>}</section>}
    </div>
  );
}

export default function UrlScanner({ onScan }) {
  const [url, setUrl] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event) {
    event.preventDefault();
    const value = url.trim();
    if (!value) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const data = await analyzeUrl(value);
      setResult(data);
      onScan("URL", value, data);
    } catch (requestError) {
      setError(getApiError(requestError));
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <PageHeader eyebrow="DETECTION TOOLS / URL" title="URL analysis" description="Inspect a link using the existing hybrid CatBoost and URLNet pipeline." />
      <section className="panel scanner-panel">
        <form onSubmit={submit}>
          <label className="field-label" htmlFor="url-input">URL to analyze</label>
          <div className="url-entry">
            <span className="field-leading"><Braces size={17} /></span>
            <input id="url-input" type="text" value={url} onChange={(event) => setUrl(event.target.value)} placeholder="https://example.com/account" autoComplete="url" required />
            <LoadingButton loading={loading} type="submit">Analyze URL <ArrowUpRight size={15} /></LoadingButton>
          </div>
          <p className="field-hint">The backend returns the model classification, probabilities, risk assessment, and available CatBoost SHAP features.</p>
        </form>
      </section>
      {error && <Notice kind="error">{error}</Notice>}
      {loading && <div className="loading-panel"><span className="loading-indicator" /><div><strong>Analyzing URL</strong><span>Waiting for the backend model and threat-intelligence checks.</span></div></div>}
      {result && <UrlResult result={result} />}
    </>
  );
}
