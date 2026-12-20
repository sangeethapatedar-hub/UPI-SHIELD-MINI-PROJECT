import { useState } from "react";
import { ArrowUpRight, Braces, ExternalLink, Info, ShieldAlert, Trash2 } from "lucide-react";
import { analyzeUrl, getApiError } from "../services/api.js";
import { getUrlAnalysis } from "../utils/scanHistory.js";
import {
  ClassificationBadge,
  DataValue,
  LoadingButton,
  Notice,
  PageHeader,
  RiskBadge,
  RiskGauge,
  SectionTitle,
  formatPercent,
} from "../components/Shared.jsx";

function UrlResult({ result }) {
  const analysis = getUrlAnalysis(result);
  const risk = result.risk_assessment || {};
  const explanation = analysis.shap_explanation || result.shap_explanation;
  const features = explanation?.top_features || [];
  const reasons = risk.reasons || [];

  return (
    <div className="mt-8 space-y-6">
      <section className="hex-glass-panel rounded-xl p-6">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div className="flex items-start gap-4">
            <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg border border-[#21B8F3]/40 bg-[#050B14]/80 text-[#21B8F3]">
              <ShieldAlert size={22} />
            </span>
            <div className="min-w-0">
              <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-[#39D5E8]">
                {analysis.urlnet_available === false
                  ? "CATBOOST URL ANALYSIS"
                  : "HYBRID URL ANALYSIS"}
              </span>
              <h2 className="mt-1 font-display text-xl text-[#F5F8FC] sm:text-2xl">
                {analysis.classification || result.prediction || "Classification not returned"}
              </h2>
              <p className="mt-1 break-all font-mono text-xs text-[#9AAABD]">
                {result.url || analysis.url}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            <ClassificationBadge classification={analysis.classification || result.prediction} />
            <RiskBadge level={risk.risk_level} />
          </div>
        </div>
      </section>

      <section className="hex-glass-panel rounded-xl p-6">
        <SectionTitle
          title="Model Predictions & Risk Summary"
          description="Actual classification probabilities and risk assessment returned by the backend."
        />
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <DataValue
            label="Hybrid Phishing Prob."
            value={formatPercent(analysis.phishing_probability)}
          />
          <DataValue
            label="Risk Score"
            value={
              risk.risk_score === undefined || risk.risk_score === null
                ? "Not returned"
                : `${risk.risk_score} / 100`
            }
          />
          <DataValue
            label="CatBoost Prob."
            value={formatPercent(analysis.catboost_probability)}
          />
          <DataValue
            label="URLNet Prob."
            value={formatPercent(analysis.urlnet_probability)}
          />
        </div>

        <div className="mt-4">
          <RiskGauge score={risk.risk_score} level={risk.risk_level} />
        </div>

        <div className="mt-5 rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/70 p-4">
          <span className="inline-flex items-center gap-1.5 font-tech text-xs uppercase tracking-wider text-[#39D5E8]">
            <Info size={14} /> Model Decision Rationale
          </span>
          <p className="mt-1.5 text-sm text-[#F5F8FC]">
            {analysis.detection_reason || "No decision rationale returned."}
          </p>
        </div>

        {risk.recommendation && (
          <div className="mt-4 rounded-lg border border-[#21B8F3]/25 bg-[#050B14]/75 p-4 text-sm">
            <strong className="font-tech uppercase tracking-wider text-[#25D6A0]">
              Recommendation:{" "}
            </strong>
            <span className="text-[#F5F8FC]">{risk.recommendation}</span>
          </div>
        )}
      </section>

      <section className="hex-glass-panel rounded-xl p-6">
        <SectionTitle
          title="Suspicious Features & Risk Indicators"
          description="Reasons reported by the backend risk assessor."
        />
        {reasons.length ? (
          <ul className="space-y-2.5">
            {reasons.map((reason, index) => (
              <li
                key={`${reason}-${index}`}
                className="flex items-start gap-2.5 rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/60 p-3 text-sm text-[#F5F8FC]"
              >
                <ArrowUpRight size={15} className="mt-0.5 shrink-0 text-[#21B8F3]" />
                <span>{reason}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-[#9AAABD]">No risk reasons were returned.</p>
        )}
      </section>

      {explanation && (
        <section className="hex-glass-panel rounded-xl p-6">
          <SectionTitle
            title="SHAP Feature Explanation (CatBoost)"
            description="Feature contributions explain the CatBoost component only, not URLNet or the hybrid ensemble."
          />
          {explanation.error ? (
            <Notice>{explanation.error}</Notice>
          ) : features.length ? (
            <div className="space-y-3">
              {features.map((feature) => {
                const magnitude = Math.abs(Number(feature.shap_value) || 0);
                const maxMagnitude = Math.max(
                  ...features.map((item) => Math.abs(Number(item.shap_value) || 0)),
                  0.000001,
                );
                const isPhishPush = Number(feature.shap_value) >= 0;
                return (
                  <div
                    className="rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/65 p-4"
                    key={feature.feature}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <strong className="font-tech text-sm text-[#F5F8FC]">
                        {feature.label || feature.feature}
                      </strong>
                      <code
                        className={`font-mono text-xs ${
                          isPhishPush ? "text-rose-300" : "text-[#25D6A0]"
                        }`}
                      >
                        {isPhishPush ? "+" : ""}
                        {Number(feature.shap_value).toFixed(4)}
                      </code>
                    </div>
                    <p className="mt-1 text-xs text-[#9AAABD]">
                      {feature.explanation ||
                        `Observed value: ${feature.actual_value ?? "not provided"}`}
                    </p>
                    <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[#0D1B2A]">
                      <div
                        className={`h-full rounded-full ${
                          isPhishPush ? "bg-rose-400" : "bg-[#25D6A0]"
                        }`}
                        style={{ width: `${Math.max(4, (magnitude / maxMagnitude) * 100)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="text-sm text-[#9AAABD]">
              No SHAP contributions were returned for this result.
            </p>
          )}

          {result.shap_summary?.length > 0 && (
            <ul className="mt-4 space-y-1.5 border-t border-[#96BEDC]/15 pt-4 text-xs text-[#9AAABD]">
              {result.shap_summary.map((item, index) => (
                <li key={`${index}-${item}`}>• {item}</li>
              ))}
            </ul>
          )}
        </section>
      )}

      {!explanation && (
        <Notice>
          The backend did not include a SHAP explanation in this response. LIME is not implemented
          by the current API.
        </Notice>
      )}

      {result.threat_intelligence && (
        <section className="hex-glass-panel flex flex-wrap items-center justify-between gap-3 rounded-xl p-5">
          <div className="flex items-center gap-2.5 font-tech text-xs uppercase tracking-wider text-[#9AAABD]">
            <ExternalLink size={15} className="text-[#21B8F3]" />
            OpenPhish Threat Intelligence
          </div>
          <span className="font-mono text-sm font-semibold text-[#F5F8FC]">
            {result.threat_intelligence.status || "No status returned"}
          </span>
        </section>
      )}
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

  function clearAll() {
    setUrl("");
    setResult(null);
    setError("");
  }

  return (
    <div className="mx-auto max-w-5xl px-4 py-12 sm:px-6 lg:px-8">
      <PageHeader
        eyebrow="DETECTION TOOLS / URL"
        title="URL Phishing Scanner"
        description="Analyse suspicious links with the available URL classification models, OpenPhish feed checks, and CatBoost SHAP explanations."
      />

      <section className="hex-glass-panel rounded-2xl p-6 sm:p-8">
        <form onSubmit={submit}>
          <label
            htmlFor="url-input"
            className="mb-2.5 block font-tech text-xs font-semibold uppercase tracking-[0.16em] text-[#9AAABD]"
          >
            Target URL
          </label>
          <div className="flex flex-col gap-3 sm:flex-row">
            <div className="relative flex-1">
              <Braces
                size={18}
                className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-[#21B8F3]"
              />
              <input
                id="url-input"
                type="text"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                placeholder="https://example.com/verify-upi"
                autoComplete="url"
                required
                className="w-full rounded-lg border border-[#96BEDC]/25 bg-[#050B14]/85 py-3.5 pl-11 pr-4 font-mono text-sm text-[#F5F8FC] placeholder-[#9AAABD]/50 outline-none transition focus:border-[#21B8F3] focus:shadow-[0_0_20px_rgba(33,184,243,0.18)]"
              />
            </div>
            <div className="flex gap-2.5">
              {url && (
                <button
                  type="button"
                  onClick={clearAll}
                  disabled={loading}
                  className="bevel-btn bevel-btn-glass px-4 py-3 text-xs"
                >
                  <Trash2 size={14} /> Clear
                </button>
              )}
              <LoadingButton loading={loading} type="submit" disabled={!url.trim()}>
                Analyse URL <ArrowUpRight size={15} />
              </LoadingButton>
            </div>
          </div>
          <p className="mt-3 font-mono text-xs text-[#9AAABD]">
            Endpoint: <code className="text-[#39D5E8]">POST /analyze-url</code> · Returns model
            classification, probabilities, risk score, and CatBoost SHAP features.
          </p>
        </form>
      </section>

      {error && <Notice kind="error">{error}</Notice>}

      {loading && (
        <div className="hex-glass-panel mt-6 flex items-center gap-4 rounded-xl p-5">
          <span className="h-3 w-3 rounded-full bg-[#21B8F3] animate-ping" />
          <div>
            <strong className="block font-tech text-sm uppercase tracking-wider text-[#F5F8FC]">
              Analysing URL
            </strong>
            <span className="text-xs text-[#9AAABD]">
              Running CatBoost, URLNet, OpenPhish, and SHAP attribution checks...
            </span>
          </div>
        </div>
      )}

      {result && <UrlResult result={result} />}
    </div>
  );
}
