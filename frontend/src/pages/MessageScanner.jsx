import { useState } from "react";
import { ClipboardPaste, MessageSquareText, ShieldAlert, Sparkles, Trash2 } from "lucide-react";
import { analyzeMessage, explainMessage, getApiError } from "../services/api.js";
import {
  ClassificationBadge,
  DataValue,
  LoadingButton,
  Notice,
  PageHeader,
  RiskBadge,
  SectionTitle,
  formatPercent,
} from "../components/Shared.jsx";

function MessageResult({ result, onExplain, explaining, explanationError }) {
  const scam = ["Scam", "SCAM"].includes(result.prediction);
  const confidence = scam ? result.scam_probability : result.ham_probability;
  const indicators = result.indicators || [];
  const limeExplanation = result.lime_explanation;

  return (
    <div className="mt-8 space-y-6">
      <section className="hex-glass-panel rounded-xl p-6">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div className="flex items-start gap-4">
            <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg border border-[#21B8F3]/40 bg-[#050B14]/80 text-[#21B8F3]">
              <ShieldAlert size={22} />
            </span>
            <div>
              <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-[#39D5E8]">
                MESSAGE CLASSIFIER
              </span>
              <h2 className="mt-1 font-display text-xl text-[#F5F8FC] sm:text-2xl">
                {result.prediction || "Classification not returned"}
              </h2>
              <p className="mt-1 font-mono text-xs text-[#9AAABD]">
                Module: {result.module || "message_detection"}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            <ClassificationBadge classification={result.prediction} />
            <RiskBadge level={result.risk_level} />
          </div>
        </div>
      </section>

      <section className="hex-glass-panel rounded-xl p-6">
        <SectionTitle
          title="Classification & Probabilities"
          description="Exact probabilities returned by the multilingual transformer classifier."
        />
        <div className="grid gap-4 sm:grid-cols-3">
          <DataValue label="Prediction" value={result.prediction || "Not returned"} />
          <DataValue
            label="Predicted-Class Confidence"
            value={formatPercent(confidence, true)}
          />
          <DataValue
            label="Risk Category"
            value={result.risk_level || "Not provided by API"}
            note="Heuristic band from scam probability: MEDIUM at 30%, HIGH at 70%; not calibrated."
          />
        </div>
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <DataValue label="Scam Probability" value={formatPercent(result.scam_probability, true)} />
          <DataValue label="Ham Probability" value={formatPercent(result.ham_probability, true)} />
        </div>
      </section>

      <section className="hex-glass-panel rounded-xl p-6">
        <SectionTitle
          title="Suspicious Indicators"
          description="Indicators returned by the message endpoint."
        />
        {indicators.length ? (
          <ul className="space-y-2">
            {indicators.map((item, index) => (
              <li
                key={`${index}-${item}`}
                className="rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/60 p-3 text-sm text-[#F5F8FC]"
              >
                {typeof item === "string" ? item : JSON.stringify(item)}
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-[#9AAABD]">
            The current message API returned no phrase-level indicators for this message.
          </p>
        )}
      </section>

      <section className="hex-glass-panel rounded-xl p-6">
        <SectionTitle
          title="LIME Explanation"
          description="Request a local explanation of which words influenced this prediction. Contributions are model estimates, not proof that a message is safe or fraudulent."
        />
        {limeExplanation ? (
          <ul className="space-y-2">
            {limeExplanation.features.map((feature, index) => (
              <li
                key={`${feature.word}-${index}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/60 p-3 text-sm text-[#F5F8FC]"
              >
                <span className="font-semibold">{feature.word}</span>
                <span className="font-mono text-xs text-[#9AAABD]">
                  {feature.effect === "supports_prediction" ? "Supports" : "Opposes"}{" "}
                  {limeExplanation.label} · weight {feature.weight.toFixed(4)}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <LoadingButton
            type="button"
            loading={explaining}
            onClick={onExplain}
            className="mt-1"
          >
            <Sparkles size={15} /> Explain with LIME
          </LoadingButton>
        )}
        {explanationError && (
          <Notice kind="error">
            {explanationError}
          </Notice>
        )}
      </section>
    </div>
  );
}

export default function MessageScanner({ onScan }) {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState(null);
  const [analyzedMessage, setAnalyzedMessage] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [explanationError, setExplanationError] = useState("");

  async function pasteClipboard() {
    try {
      const text = await navigator.clipboard.readText();
      if (text) {
        setMessage(text);
        setError("");
      }
    } catch {
      setError("Clipboard access was denied. Please paste manually with Ctrl+V.");
    }
  }

  function clearAll() {
    setMessage("");
    setResult(null);
    setAnalyzedMessage("");
    setError("");
    setExplanationError("");
  }

  async function submit(event) {
    event.preventDefault();
    const value = message.trim();
    if (!value) return;
    setLoading(true);
    setError("");
    setExplanationError("");
    setResult(null);
    try {
      const data = await analyzeMessage(value);
      setResult(data);
      setAnalyzedMessage(value);
      onScan("SMS", value, data);
    } catch (requestError) {
      setError(getApiError(requestError));
    } finally {
      setLoading(false);
    }
  }

  async function requestExplanation() {
    setExplaining(true);
    setExplanationError("");
    try {
      const data = await explainMessage(analyzedMessage);
      setResult((current) => ({ ...current, ...data }));
    } catch (requestError) {
      setExplanationError(getApiError(requestError));
    } finally {
      setExplaining(false);
    }
  }

  return (
    <div className="mx-auto max-w-5xl px-4 py-12 sm:px-6 lg:px-8">
      <PageHeader
        eyebrow="DETECTION TOOLS / TEXT MESSAGE"
        title="Text Message Scam Scanner"
        description="Inspect SMS or chat messages using the trained multilingual classifier when its model is installed. The API reports an error instead of guessing when it is unavailable."
      />

      <section className="hex-glass-panel rounded-2xl p-6 sm:p-8">
        <form onSubmit={submit}>
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor="message-input"
              className="font-tech text-xs font-semibold uppercase tracking-[0.16em] text-[#9AAABD]"
            >
              Message Text
            </label>
            <button
              type="button"
              onClick={pasteClipboard}
              disabled={loading || explaining}
              className="inline-flex items-center gap-1.5 font-mono text-xs text-[#39D5E8] transition hover:text-[#21B8F3]"
            >
              <ClipboardPaste size={14} /> Paste Message
            </button>
          </div>

          <textarea
            id="message-input"
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            placeholder="Paste the SMS, WhatsApp, or payment alert message you want to check..."
            rows={7}
            maxLength={10000}
            required
            className="w-full rounded-lg border border-[#96BEDC]/25 bg-[#050B14]/85 p-4 font-sans text-sm leading-relaxed text-[#F5F8FC] placeholder-[#9AAABD]/50 outline-none transition focus:border-[#21B8F3] focus:shadow-[0_0_20px_rgba(33,184,243,0.18)]"
          />

          <div className="mt-5 flex flex-wrap items-center justify-between gap-4">
            <span className="inline-flex items-center gap-2 font-mono text-xs text-[#9AAABD]">
              <MessageSquareText size={14} className="text-[#21B8F3]" />
              Endpoint: <code className="text-[#39D5E8]">POST /analyze-message</code>
            </span>
            <div className="flex flex-wrap items-center gap-3">
              {message && (
                <button
                  type="button"
                  onClick={clearAll}
                  disabled={loading || explaining}
                  className="bevel-btn bevel-btn-glass px-4 py-3 text-xs"
                >
                  <Trash2 size={14} /> Clear
                </button>
              )}
              <LoadingButton
                loading={loading}
                type="submit"
                disabled={!message.trim() || explaining}
              >
                <ShieldAlert size={15} /> Analyse Message
              </LoadingButton>
            </div>
          </div>
        </form>
      </section>

      {error && <Notice kind="error">{error}</Notice>}

      {loading && (
        <div className="hex-glass-panel mt-6 flex items-center gap-4 rounded-xl p-5">
          <span className="h-3 w-3 rounded-full bg-[#21B8F3] animate-ping" />
          <div>
            <strong className="block font-tech text-sm uppercase tracking-wider text-[#F5F8FC]">
              Analysing Message
            </strong>
            <span className="text-xs text-[#9AAABD]">
              Running the configured message classifier...
            </span>
          </div>
        </div>
      )}

      {result && (
        <MessageResult
          result={result}
          onExplain={requestExplanation}
          explaining={explaining}
          explanationError={explanationError}
        />
      )}
    </div>
  );
}
