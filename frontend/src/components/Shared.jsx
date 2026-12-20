import { AlertTriangle, CheckCircle2, Info, Loader2, ShieldAlert } from "lucide-react";

export function formatPercent(value, unitInterval = false) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "Not returned";
  }
  const numeric = Number(value);
  const pct = unitInterval ? numeric * 100 : numeric;
  return `${pct.toFixed(1)}%`;
}

export function PageHeader({ eyebrow, title, description }) {
  return (
    <header className="mb-8 border-b border-[#96BEDC]/15 pb-6">
      {eyebrow && (
        <div className="mb-3 inline-flex items-center gap-2 rounded-sm border border-[#21B8F3]/30 bg-[#0D1B2A]/80 px-3 py-1 font-tech text-xs font-semibold uppercase tracking-[0.18em] text-[#39D5E8]">
          <span className="h-1.5 w-1.5 rounded-full bg-[#21B8F3] shadow-[0_0_8px_#21B8F3]" />
          {eyebrow}
        </div>
      )}
      <h1 className="font-display text-2xl tracking-wide text-[#F5F8FC] sm:text-3xl md:text-4xl">
        {title}
      </h1>
      {description && (
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-[#9AAABD] sm:text-base">
          {description}
        </p>
      )}
    </header>
  );
}

export function SectionTitle({ title, description }) {
  return (
    <div className="mb-4">
      <h2 className="font-tech text-lg font-semibold uppercase tracking-wider text-[#F5F8FC]">
        {title}
      </h2>
      {description && <p className="mt-1 text-sm text-[#9AAABD]">{description}</p>}
    </div>
  );
}

export function DataValue({ label, value, note }) {
  return (
    <div className="rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/65 p-4">
      <span className="block font-tech text-[11px] font-medium uppercase tracking-[0.14em] text-[#9AAABD]">
        {label}
      </span>
      <strong className="mt-1.5 block font-mono text-lg font-semibold text-[#F5F8FC] break-words">
        {value ?? "Not returned"}
      </strong>
      {note && <span className="mt-1 block text-xs text-[#9AAABD]/80">{note}</span>}
    </div>
  );
}

export function ClassificationBadge({ classification }) {
  const normalized = String(classification || "").toUpperCase();
  const isDanger = ["PHISHING", "SCAM", "MALICIOUS", "HIGH RISK", "SUSPICIOUS"].some((k) =>
    normalized.includes(k),
  );
  const isSafe = ["LEGITIMATE", "HAM", "SAFE", "LOW RISK"].some((k) => normalized.includes(k));

  const style = isDanger
    ? "border-rose-400/40 bg-rose-500/15 text-rose-300"
    : isSafe
      ? "border-[#25D6A0]/45 bg-[#25D6A0]/15 text-[#25D6A0]"
      : "border-[#21B8F3]/40 bg-[#21B8F3]/15 text-[#39D5E8]";

  const Icon = isDanger ? ShieldAlert : isSafe ? CheckCircle2 : Info;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-3 py-1 font-tech text-xs font-semibold uppercase tracking-wider ${style}`}
    >
      <Icon size={14} />
      {classification || "Unassessed"}
    </span>
  );
}

export function RiskBadge({ level }) {
  const normalized = String(level || "").toUpperCase();
  if (!normalized) return null;

  const style =
    normalized === "HIGH"
      ? "border-rose-400/40 bg-rose-500/15 text-rose-300"
      : normalized === "MEDIUM"
        ? "border-amber-400/40 bg-amber-500/15 text-amber-300"
        : "border-[#25D6A0]/40 bg-[#25D6A0]/15 text-[#25D6A0]";

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-3 py-1 font-mono text-xs font-semibold uppercase tracking-wider ${style}`}
    >
      RISK: {normalized}
    </span>
  );
}

export function Notice({ kind = "info", children }) {
  const isError = kind === "error";
  const Icon = isError ? AlertTriangle : Info;
  return (
    <div
      role={isError ? "alert" : "status"}
      className={`mt-5 flex items-start gap-3 rounded-lg border p-4 text-sm leading-relaxed ${
        isError
          ? "border-rose-400/35 bg-rose-950/35 text-rose-200"
          : "border-[#21B8F3]/25 bg-[#0D1B2A]/75 text-[#9AAABD]"
      }`}
    >
      <Icon size={18} className={`mt-0.5 shrink-0 ${isError ? "text-rose-400" : "text-[#21B8F3]"}`} />
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
}

export function LoadingButton({ loading, children, className = "", disabled, ...props }) {
  return (
    <button
      disabled={loading || disabled}
      className={`bevel-btn bevel-btn-primary px-6 py-3 text-xs sm:text-sm ${className}`}
      {...props}
    >
      {loading && <Loader2 size={16} className="animate-spin" />}
      {children}
    </button>
  );
}

export function RiskGauge({ score, level }) {
  const numeric = Number.isFinite(Number(score)) ? Math.max(0, Math.min(100, Number(score))) : null;
  const barColor =
    level === "HIGH" || (numeric !== null && numeric >= 70)
      ? "from-rose-500 to-rose-400"
      : level === "MEDIUM" || (numeric !== null && numeric >= 30)
        ? "from-amber-400 to-yellow-300"
        : "from-[#21B8F3] to-[#25D6A0]";

  return (
    <div className="rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/70 p-4">
      <div className="mb-2 flex items-center justify-between font-tech text-xs uppercase tracking-wider text-[#9AAABD]">
        <span>Risk Assessment Meter</span>
        <span className="font-mono text-sm font-semibold text-[#F5F8FC]">
          {numeric !== null ? `${numeric} / 100` : "Not assessed"}
        </span>
      </div>
      <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#0D1B2A]">
        <div
          className={`h-full rounded-full bg-gradient-to-r ${barColor} transition-all duration-700 ease-out`}
          style={{ width: `${numeric ?? 0}%` }}
        />
      </div>
      <div className="mt-2 flex justify-between font-mono text-[10px] text-[#9AAABD]/70">
        <span>0 · LOW</span>
        <span>30 · MEDIUM</span>
        <span>70 · HIGH</span>
        <span>100</span>
      </div>
    </div>
  );
}
