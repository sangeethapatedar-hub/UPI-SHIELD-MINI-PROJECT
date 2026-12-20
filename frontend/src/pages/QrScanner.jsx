import { useEffect, useState } from "react";
import { ImagePlus, QrCode, ScanLine, ShieldAlert, Trash2, UploadCloud } from "lucide-react";
import { scanQr, getApiError } from "../services/api.js";
import {
  ClassificationBadge,
  DataValue,
  LoadingButton,
  Notice,
  PageHeader,
  RiskBadge,
  RiskGauge,
  SectionTitle,
} from "../components/Shared.jsx";

function formatShapScore(value, units) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return "Not returned";
  }
  return `${Number(value).toFixed(1)} ${units}`;
}

function UpiShapBreakdown({ explanation }) {
  const units = explanation.feature_units || "risk points";
  const features = explanation.all_features || explanation.top_features || [];
  const maxMagnitude = Math.max(
    ...features.map((feature) => Math.abs(Number(feature.shap_value) || 0)),
    0.000001,
  );

  return (
    <div className="space-y-4">
      <div className="grid gap-4 sm:grid-cols-2">
        <DataValue label="SHAP baseline" value={formatShapScore(explanation.baseline, units)} />
        <DataValue label="Explained score" value={formatShapScore(explanation.output_value, units)} />
      </div>
      <div className="rounded-lg border border-[#21B8F3]/25 bg-[#050B14]/70 p-3.5 text-xs leading-relaxed text-[#9AAABD]">
        These are contributions to the UPI rule-based risk score, not an identity check. A zero
        contribution means that feature did not change this score; it does not verify the
        recipient.
      </div>
      {features.length ? (
        <div className="space-y-3" aria-label="UPI SHAP feature contributions">
          {features.map((feature) => {
            const rawValue = feature.shap_value;
            const value =
              rawValue === null || rawValue === undefined ? Number.NaN : Number(rawValue);
            const magnitude = Number.isFinite(value) ? Math.abs(value) : 0;
            const indicatorState =
              feature.actual_value === true
                ? "Present"
                : feature.actual_value === false
                  ? "Not present"
                  : "Not returned";

            return (
              <article
                className="rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/65 p-4"
                key={feature.feature}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <strong className="font-tech text-sm text-[#F5F8FC]">
                      {feature.label || feature.feature}
                    </strong>
                    <span className="ml-2 font-mono text-[11px] text-[#9AAABD]">
                      Indicator: {indicatorState}
                    </span>
                  </div>
                  <span
                    className={`font-mono text-xs ${
                      value > 0 ? "text-rose-300" : "text-[#9AAABD]"
                    }`}
                  >
                    {feature.direction || "Direction not returned"}
                  </span>
                </div>
                <p className="mt-1.5 text-xs text-[#9AAABD]">
                  {feature.explanation || "No feature explanation was returned."}
                </p>
                <div className="mt-3 flex items-center gap-3">
                  <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#0D1B2A]">
                    <div
                      className={`h-full rounded-full ${
                        value > 0
                          ? "bg-rose-400"
                          : value < 0
                            ? "bg-[#25D6A0]"
                            : "bg-[#9AAABD]/30"
                      }`}
                      style={{ width: `${(magnitude / maxMagnitude) * 100}%` }}
                    />
                  </div>
                  <code className="font-mono text-xs text-[#F5F8FC]">
                    {value > 0 ? "+" : ""}
                    {formatShapScore(rawValue, units)}
                  </code>
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <p className="text-sm text-[#9AAABD]">No SHAP feature contributions were returned.</p>
      )}
    </div>
  );
}

function QrResult({ result }) {
  const extracted = result.extracted_content || {};
  const upi = result.upi_analysis || {};
  const risk = result.risk_assessment || {};
  const urlAnalysis = result.url_analysis || {};
  const explanation = result.shap_explanation || urlAnalysis.shap_explanation;
  const upiSummary =
    result.qr_type === "upi_payment"
      ? [
          upi.payee_name && `Payee: ${upi.payee_name}`,
          upi.upi_id && `UPI ID: ${upi.upi_id}`,
        ]
          .filter(Boolean)
          .join(" · ")
      : "";
  const content =
    extracted.url || extracted.uri || extracted.content || urlAnalysis.url || upiSummary;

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
                QR PAYLOAD ANALYSIS ·{" "}
                {String(result.qr_type || "UNKNOWN")
                  .replaceAll("_", " ")
                  .toUpperCase()}
              </span>
              <h2 className="mt-1 font-display text-xl text-[#F5F8FC] sm:text-2xl">
                {result.prediction || "Classification not returned"}
              </h2>
              <p className="mt-1 break-all font-mono text-xs text-[#9AAABD]">
                {content || "The backend did not return a decoded payload."}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            <ClassificationBadge classification={result.prediction} />
            <RiskBadge level={risk.risk_level} />
          </div>
        </div>
      </section>

      <section className="hex-glass-panel rounded-xl p-6">
        <SectionTitle
          title="Decoded Payload & Risk Assessment"
          description="Decoded content and assessment returned by the QR pipeline."
        />
        <div className="grid gap-4 sm:grid-cols-3">
          <DataValue
            label="QR Content Type"
            value={String(extracted.type || result.qr_type || "Not returned").replaceAll("_", " ")}
          />
          <DataValue
            label="Risk Score"
            value={
              risk.risk_score === null || risk.risk_score === undefined
                ? "Not assessed"
                : `${risk.risk_score} / 100`
            }
          />
          <DataValue label="Risk Category" value={risk.risk_level || "Not assessed"} />
        </div>

        <div className="mt-4">
          <RiskGauge score={risk.risk_score} level={risk.risk_level} />
        </div>

        {result.qr_type === "upi_payment" && (
          <div className="mt-6 border-t border-[#96BEDC]/15 pt-6">
            <SectionTitle title="Extracted UPI Payment Details" />
            <div className="grid gap-4 sm:grid-cols-3">
              <DataValue label="Payee Name" value={upi.payee_name || "Not provided"} />
              <DataValue label="UPI ID" value={upi.upi_id || "Not provided"} />
              <DataValue
                label="Amount"
                value={[upi.amount, upi.currency].filter(Boolean).join(" ") || "Not specified"}
              />
              {upi.transaction_note && (
                <DataValue label="Transaction Note" value={upi.transaction_note} />
              )}
              {upi.validation &&
                Object.entries(upi.validation).map(([key, value]) => (
                  <DataValue
                    key={key}
                    label={key.replaceAll("_", " ")}
                    value={value === true ? "Yes" : value === false ? "No" : String(value)}
                  />
                ))}
            </div>
          </div>
        )}

        {risk.recommendation && (
          <div className="mt-5 rounded-lg border border-[#21B8F3]/25 bg-[#050B14]/75 p-4 text-sm">
            <strong className="font-tech uppercase tracking-wider text-[#39D5E8]">
              Recommendation:{" "}
            </strong>
            <span className="text-[#F5F8FC]">{risk.recommendation}</span>
          </div>
        )}
      </section>

      {risk.reasons?.length > 0 && (
        <section className="hex-glass-panel rounded-xl p-6">
          <SectionTitle title="Risk Indicators" />
          <ul className="space-y-2.5">
            {risk.reasons.map((reason, index) => (
              <li
                key={`${index}-${reason}`}
                className="flex items-start gap-2.5 rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/60 p-3 text-sm text-[#F5F8FC]"
              >
                <ScanLine size={15} className="mt-0.5 shrink-0 text-[#21B8F3]" />
                <span>{reason}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {explanation && (
        <section className="hex-glass-panel rounded-xl p-6">
          <SectionTitle
            title="Detection Explanations (SHAP)"
            description={
              result.qr_type === "upi_payment"
                ? "Feature-by-feature Shapley breakdown of the UPI rule-based risk score."
                : "CatBoost feature contributions; this does not explain URLNet or the hybrid ensemble."
            }
          />
          {explanation.error ? (
            <Notice>{explanation.error}</Notice>
          ) : result.qr_type === "upi_payment" ? (
            <UpiShapBreakdown explanation={explanation} />
          ) : explanation.top_features?.length ? (
            <div className="space-y-3">
              {explanation.top_features.map((feature) => (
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
                        feature.shap_value >= 0 ? "text-rose-300" : "text-[#25D6A0]"
                      }`}
                    >
                      {Number(feature.shap_value) >= 0 ? "+" : ""}
                      {Number(feature.shap_value).toFixed(4)}
                    </code>
                  </div>
                  <p className="mt-1 text-xs text-[#9AAABD]">{feature.explanation}</p>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-[#9AAABD]">No SHAP contributions were returned.</p>
          )}
        </section>
      )}

      {!explanation && (
        <Notice>
          The QR response did not include an explanation. The result above is the backend&apos;s
          classification only.
        </Notice>
      )}
    </div>
  );
}

export default function QrScanner({ onScan }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [isDragging, setIsDragging] = useState(false);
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

  function validateAndSetFile(selected) {
    setResult(null);
    setError("");
    if (!selected) {
      setFile(null);
      return;
    }
    const supportedImage =
      ["image/png", "image/jpeg"].includes(selected.type) ||
      /\.(png|jpe?g)$/i.test(selected.name);
    if (!supportedImage) {
      setFile(null);
      setError("Choose a PNG, JPG, or JPEG image.");
      return;
    }
    setFile(selected);
  }

  function chooseFile(event) {
    validateAndSetFile(event.target.files?.[0] || null);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    const dropped = event.dataTransfer?.files?.[0] || null;
    validateAndSetFile(dropped);
  }

  function clearAll() {
    setFile(null);
    setResult(null);
    setError("");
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
    <div className="mx-auto max-w-5xl px-4 py-12 sm:px-6 lg:px-8">
      <PageHeader
        eyebrow="DETECTION TOOLS / QR CODE"
        title="QR Code Security Scanner"
        description="Upload or drag-and-drop a QR code image. The backend decodes the payload with OpenCV & PyZbar and assesses website URLs or UPI payment URIs."
      />

      <section className="hex-glass-panel rounded-2xl p-6 sm:p-8">
        <form onSubmit={submit}>
          <label
            htmlFor="qr-file"
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`relative flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition-all sm:p-12 ${
              isDragging
                ? "border-[#39D5E8] bg-[#21B8F3]/10 shadow-[0_0_28px_rgba(33,184,243,0.2)]"
                : "border-[#21B8F3]/45 bg-[#050B14]/65 hover:border-[#21B8F3] hover:bg-[#0D1B2A]/60"
            }`}
          >
            {preview ? (
              <div className="relative mb-4 overflow-hidden rounded-lg border border-[#21B8F3]/40 bg-[#050B14] p-2">
                <img
                  src={preview}
                  alt="Selected QR code preview"
                  className="max-h-56 w-auto rounded object-contain"
                />
                {loading && (
                  <div
                    aria-hidden="true"
                    className="scan-sweep-line pointer-events-none absolute inset-x-0 top-0 h-1 bg-gradient-to-r from-transparent via-[#21B8F3] to-transparent shadow-[0_0_12px_#21B8F3]"
                  />
                )}
              </div>
            ) : (
              <span className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl border border-[#21B8F3]/35 bg-[#0D1B2A] text-[#21B8F3] shadow-[0_0_24px_rgba(33,184,243,0.18)]">
                <UploadCloud size={28} />
              </span>
            )}

            <strong className="font-tech text-base uppercase tracking-wider text-[#F5F8FC]">
              {file ? file.name : "Drag & drop a QR image or click to browse"}
            </strong>
            <span className="mt-1.5 font-mono text-xs text-[#9AAABD]">
              {file
                ? `${(file.size / 1024).toFixed(1)} KB · Ready for /scan-qr`
                : "Supports PNG, JPG, JPEG images"}
            </span>

            <span className="bevel-btn bevel-btn-glass mt-5 px-5 py-2 text-xs">
              <ImagePlus size={14} /> {file ? "Change Image" : "Browse Files"}
            </span>

            <input
              id="qr-file"
              type="file"
              accept="image/png,image/jpeg,.png,.jpg,.jpeg"
              onChange={chooseFile}
              className="sr-only"
            />
          </label>

          <div className="mt-6 flex flex-wrap items-center justify-between gap-4">
            <span className="font-mono text-xs text-[#9AAABD]">
              Endpoint: <code className="text-[#39D5E8]">POST /scan-qr</code>
            </span>
            <div className="flex flex-wrap items-center gap-3">
              {file && (
                <button
                  type="button"
                  onClick={clearAll}
                  disabled={loading}
                  className="bevel-btn bevel-btn-glass px-4 py-3 text-xs"
                >
                  <Trash2 size={14} /> Clear
                </button>
              )}
              <LoadingButton loading={loading} type="submit" disabled={!file}>
                <QrCode size={15} /> Scan QR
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
              Scanning QR Code
            </strong>
            <span className="text-xs text-[#9AAABD]">
              Decoding image and evaluating payload through the backend pipeline...
            </span>
          </div>
        </div>
      )}

      {result && <QrResult result={result} />}
    </div>
  );
}
