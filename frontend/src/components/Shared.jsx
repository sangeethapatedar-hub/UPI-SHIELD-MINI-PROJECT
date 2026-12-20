import { AlertCircle, CheckCircle2, Info, LoaderCircle } from "lucide-react";
import { displayClassification } from "../utils/scanHistory.js";

export function PageHeader({ eyebrow, title, description, children }) {
  return (
    <div className="page-heading">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {children && <div className="heading-actions">{children}</div>}
    </div>
  );
}

export function Notice({ kind = "info", children }) {
  const Icon = kind === "error" ? AlertCircle : kind === "success" ? CheckCircle2 : Info;
  return <div className={`notice ${kind}`} role={kind === "error" ? "alert" : "status"}><Icon size={17} /><div>{children}</div></div>;
}

export function RiskBadge({ level }) {
  const normalized = String(level || "").toUpperCase();
  if (!normalized || normalized === "UNASSESSED") {
    return <span className="risk-badge neutral">Not assessed</span>;
  }
  return <span className={`risk-badge ${normalized.toLowerCase()}`}>{normalized}</span>;
}

export function ClassificationBadge({ classification }) {
  const label = classification || "Unassessed";
  const safe = ["LEGITIMATE", "Legitimate", "Ham", "HAM"].includes(classification);
  const unknown = !classification || classification === "Unassessed";
  return <span className={`classification-badge ${safe ? "safe" : unknown ? "neutral" : "danger"}`}>{label}</span>;
}

export function LoadingButton({ loading, children, ...props }) {
  const { disabled, ...buttonProps } = props;
  return <button className="button button-primary" disabled={loading || disabled} {...buttonProps}>{loading ? <><LoaderCircle className="spin" size={16} /> Analyzing</> : children}</button>;
}

export function DataValue({ label, value, note }) {
  return <div className="data-value"><span>{label}</span><strong>{value ?? "Not returned"}</strong>{note && <small>{note}</small>}</div>;
}

export function SectionTitle({ title, description, action }) {
  return <div className="section-title"><div><h2>{title}</h2>{description && <p>{description}</p>}</div>{action}</div>;
}

export function formatPercent(value, fraction = false) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "Not returned";
  const percent = fraction ? Number(value) * 100 : Number(value);
  return `${percent.toFixed(2)}%`;
}

export function formatDate(value) {
  if (!value) return "—";
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
}
