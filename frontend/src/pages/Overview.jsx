import { useMemo } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, CircleCheck, Clock3, Link2, MessageSquareText, QrCode, ShieldAlert, ShieldCheck } from "lucide-react";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { ClassificationBadge, Notice, PageHeader, RiskBadge, SectionTitle, formatDate } from "../components/Shared.jsx";
import { isUrlScan } from "../utils/scanHistory.js";

const COLORS = ["#54c5dc", "#f06d73", "#8192a3"];

function Metric({ label, value, detail, icon: Icon, tone = "" }) {
  return (
    <article className="metric-card">
      <div className={`metric-icon ${tone}`}><Icon size={18} /></div>
      <div className="metric-copy"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>
    </article>
  );
}

function Distribution({ title, scans, getValue, labels, colors, unavailableMessage }) {
  const data = labels.map(({ key, name }) => ({
    name,
    value: scans.filter((scan) => getValue(scan) === key).length,
  }));
  const total = data.reduce((sum, item) => sum + item.value, 0);

  return (
    <section className="panel distribution-panel">
      <SectionTitle title={title} description="Based on completed scans in this browser session" />
      {total === 0 ? (
        <div className="chart-empty">
          <span>{scans.length ? unavailableMessage : "No scan data yet"}</span>
          <small>{scans.length ? "The APIs did not return this value for the completed scans." : "Run an analysis to populate this chart."}</small>
        </div>
      ) : (
        <div className="distribution-content">
          <div className="donut-wrap">
            <ResponsiveContainer width="100%" height={174}>
              <PieChart>
                <Pie data={data} dataKey="value" nameKey="name" innerRadius={51} outerRadius={70} paddingAngle={3} stroke="none">
                  {data.map((entry, index) => <Cell key={entry.name} fill={colors[index]} />)}
                </Pie>
                <Tooltip contentStyle={{ background: "#111a24", border: "1px solid #2a3948", borderRadius: 6, color: "#e8eef4" }} />
              </PieChart>
            </ResponsiveContainer>
            <div className="donut-total"><strong>{total}</strong><span>scans</span></div>
          </div>
          <div className="chart-legend">
            {data.map((item, index) => <div key={item.name}><span className="legend-name"><i style={{ backgroundColor: colors[index] }} />{item.name}</span><strong>{item.value}</strong></div>)}
          </div>
        </div>
      )}
    </section>
  );
}

export default function Overview({ scans, apiState }) {
  const metrics = useMemo(() => {
    const urlScans = scans.filter(isUrlScan);
    const messages = scans.filter((scan) => scan.type === "SMS");
    const qrCodes = scans.filter((scan) => scan.type === "QR");
    const safeUrls = urlScans.filter((scan) => ["LEGITIMATE", "Legitimate"].includes(scan.classification)).length;
    const phishingUrls = urlScans.filter((scan) => ["PHISHING", "Phishing"].includes(scan.classification)).length;
    const highRisk = scans.filter((scan) => scan.riskLevel === "HIGH").length;
    return { urlScans, messages, qrCodes, safeUrls, phishingUrls, highRisk };
  }, [scans]);

  const threatLabels = [
    { key: "safe", name: "Legitimate" },
    { key: "threat", name: "Threat detected" },
    { key: "unknown", name: "Unassessed" },
  ];
  const riskLabels = [
    { key: "LOW", name: "Low" },
    { key: "MEDIUM", name: "Medium" },
    { key: "HIGH", name: "High" },
  ];
  const threatValue = (scan) => {
    if (["LEGITIMATE", "Legitimate", "Ham", "HAM"].includes(scan.classification)) return "safe";
    if (["PHISHING", "Phishing", "Scam", "SCAM"].includes(scan.classification)) return "threat";
    return "unknown";
  };
  const riskValue = (scan) => scan.riskLevel;

  return (
    <>
      <PageHeader eyebrow="SECURITY OPERATIONS" title="Overview" description="A clear view of analysis activity and returned detections." />
      {apiState === "offline" && <Notice kind="error">UPI Shield API is not reachable. Start the backend to run analyses; no sample or placeholder detections are shown.</Notice>}
      <Notice>Dashboard metrics and recent activity reflect scans completed in this browser session only. The backend does not provide persistent analytics or history.</Notice>

      <div className="metric-grid">
        <Metric label="URLs analyzed" value={metrics.urlScans.length} detail="URL and website QR scans" icon={Link2} />
        <Metric label="Legitimate URLs" value={metrics.safeUrls} detail="Backend classification" icon={ShieldCheck} tone="green" />
        <Metric label="Phishing URLs" value={metrics.phishingUrls} detail="Backend classification" icon={ShieldAlert} tone="red" />
        <Metric label="Messages analyzed" value={metrics.messages.length} detail="Scam / ham model requests" icon={MessageSquareText} tone="blue" />
        <Metric label="QR codes scanned" value={metrics.qrCodes.length} detail="All supported QR payloads" icon={QrCode} tone="violet" />
        <Metric label="High-risk detections" value={metrics.highRisk} detail="Only where risk level is returned" icon={CircleCheck} tone="amber" />
      </div>

      <div className="chart-grid">
        <Distribution title="Threat distribution" scans={scans} getValue={threatValue} labels={threatLabels} colors={COLORS} />
        <Distribution title="Risk levels" scans={scans} getValue={riskValue} labels={riskLabels} colors={["#54c5dc", "#e7ae54", "#f06d73"]} unavailableMessage="No risk categories returned" />
      </div>

      <section className="panel activity-panel">
        <SectionTitle title="Recent activity" description="Latest results returned by the analysis API" action={<Link className="text-link" to="/history">View scan history <ArrowRight size={14} /></Link>} />
        {scans.length === 0 ? (
          <div className="empty-activity"><Clock3 size={18} /><div><strong>No activity recorded</strong><span>Your successful analyses will appear here for this browser session.</span></div><Link to="/url">Analyze a URL <ArrowRight size={14} /></Link></div>
        ) : (
          <div className="table-scroll"><table><thead><tr><th>TYPE</th><th>INPUT</th><th>DETECTION</th><th>RISK</th><th>TIME</th></tr></thead><tbody>
            {scans.slice(0, 5).map((scan) => <tr key={scan.id}><td><span className="scan-type">{scan.type === "URL" ? <Link2 size={14} /> : scan.type === "QR" ? <QrCode size={14} /> : <MessageSquareText size={14} />}{scan.type}</span></td><td className="input-cell">{scan.inputSummary}</td><td><ClassificationBadge classification={scan.classification} /></td><td><RiskBadge level={scan.riskLevel} /></td><td className="time-cell">{formatDate(scan.timestamp)}</td></tr>)}
          </tbody></table></div>
        )}
      </section>
    </>
  );
}
