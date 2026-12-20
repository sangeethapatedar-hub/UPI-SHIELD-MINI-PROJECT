import { useState } from "react";
import { MessageSquareText, ShieldAlert, Sparkles } from "lucide-react";
import { analyzeMessage, getApiError } from "../services/api.js";
import { ClassificationBadge, DataValue, LoadingButton, Notice, PageHeader, RiskBadge, SectionTitle, formatPercent } from "../components/Shared.jsx";

function MessageResult({ result }) {
  const scam = ["Scam", "SCAM"].includes(result.prediction);
  const confidence = scam ? result.scam_probability : result.ham_probability;
  const indicators = result.indicators || [];
  return (
    <div className="result-stack">
      <section className="result-banner">
        <div className="result-symbol"><ShieldAlert size={20} /></div>
        <div className="result-main"><span className="result-kicker">MESSAGE MODEL ANALYSIS</span><h2>{result.prediction || "Classification not returned"}</h2><p className="result-target">Existing multilingual message model response</p></div>
        <div className="result-tags"><ClassificationBadge classification={result.prediction} /><RiskBadge level={result.risk_level} /></div>
      </section>
      <section className="panel result-panel">
        <SectionTitle title="Model output" description={`Detection module: ${result.module || "not specified"}`} />
        <div className="data-grid three">
          <DataValue label="Prediction" value={result.prediction || "Not returned"} />
          <DataValue label="Predicted-class probability" value={formatPercent(confidence, true)} />
          <DataValue label="Risk category" value={result.risk_level || "Not provided by this API"} note="No risk band or score is returned by the message model." />
        </div>
        <div className="probability-row"><DataValue label="Scam probability" value={formatPercent(result.scam_probability, true)} /><DataValue label="Ham probability" value={formatPercent(result.ham_probability, true)} /></div>
      </section>
      <section className="panel result-panel">
        <SectionTitle title="Indicators" description="Only indicators returned by the message endpoint are shown." />
        {indicators.length ? <ul className="indicator-list">{indicators.map((item, index) => <li key={`${index}-${item}`}>{typeof item === "string" ? item : JSON.stringify(item)}</li>)}</ul> : <p className="empty-note">The current message API returned no suspicious-phrase indicators or explanation.</p>}
      </section>
      <Notice><Sparkles size={16} /> No SHAP or LIME explanation is provided by the message detection endpoint.</Notice>
    </div>
  );
}

export default function MessageScanner({ onScan }) {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event) {
    event.preventDefault();
    const value = message.trim();
    if (!value) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const data = await analyzeMessage(value);
      setResult(data);
      onScan("SMS", value, data);
    } catch (requestError) {
      setError(getApiError(requestError));
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <PageHeader eyebrow="DETECTION TOOLS / MESSAGE" title="Message analysis" description="Check an SMS or chat message with the existing multilingual scam classifier." />
      <section className="panel scanner-panel">
        <form onSubmit={submit}>
          <label className="field-label" htmlFor="message-input">Message text</label>
          <textarea id="message-input" className="message-input" value={message} onChange={(event) => setMessage(event.target.value)} placeholder="Paste the message you want to check…" rows={7} maxLength={10000} required />
          <div className="form-actions"><span className="field-hint"><MessageSquareText size={14} /> Message is sent to the backend for prediction. Maximum 10,000 characters in this form.</span><LoadingButton loading={loading} type="submit" disabled={!message.trim()}><ShieldAlert size={15} /> Analyze message</LoadingButton></div>
        </form>
      </section>
      {error && <Notice kind="error">{error}</Notice>}
      {loading && <div className="loading-panel"><span className="loading-indicator" /><div><strong>Analyzing message</strong><span>Waiting for the trained multilingual model.</span></div></div>}
      {result && <MessageResult result={result} />}
    </>
  );
}
