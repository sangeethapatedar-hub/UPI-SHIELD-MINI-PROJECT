import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  Cpu,
  ExternalLink,
  Layers,
  Link2,
  MessageSquareText,
  QrCode,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { AnimatedNumber, LetterReveal, SectionReveal } from "../components/MotionPrimitives.jsx";

const CYBER_STATS = [
  {
    id: "ncrp-2025",
    label: "Financial Fraud Complaints (NCRP)",
    target: 2402579,
    decimals: 0,
    prefix: "",
    suffix: "",
    period: "Calendar Year 2025",
    source: "National Cyber Crime Reporting Portal / MHA",
    url: "https://cybercrime.gov.in/",
  },
  {
    id: "i4c-saved",
    label: "Cumulative Fraud Funds Saved (Helpline 1930)",
    target: 8189,
    decimals: 0,
    prefix: "₹",
    suffix: " Cr+",
    period: "Up to Dec 31, 2025",
    source: "I4C / Press Information Bureau (PIB)",
    url: "https://www.pib.gov.in/",
  },
  {
    id: "upi-fy24",
    label: "Domestic UPI Fraud Cases (₹1,087 Cr)",
    target: 13.42,
    decimals: 2,
    prefix: "",
    suffix: " Lakh",
    period: "FY 2023–24",
    source: "Ministry of Finance / Parliament",
    url: "https://sansad.in/",
  },
  {
    id: "rbi-fy25",
    label: "Bank-Reported Card & Internet Frauds (₹821.88 Cr)",
    target: 144855,
    decimals: 0,
    prefix: "",
    suffix: "",
    period: "FY 2024–25",
    source: "Reserve Bank of India (RBI)",
    url: "https://www.rbi.org.in/",
  },
  {
    id: "certin-2025",
    label: "Cyber Security Incidents Handled",
    target: 2944248,
    decimals: 0,
    prefix: "",
    suffix: "+",
    period: "Calendar Year 2025",
    source: "CERT-In (Indian Computer Emergency Response Team)",
    url: "https://www.cert-in.org.in/",
  },
];

const FEATURE_MODULES = [
  {
    title: "QR CODE SECURITY",
    subtitle: "Scan Smart. Pay Safely.",
    description:
      "Decode QR images with OpenCV & PyZbar, identify website URLs or UPI payment URIs, and evaluate payload risk before authorizing any transfer.",
    to: "/qr",
    icon: QrCode,
    tag: "OPENCV · PYZBAR · UPI RISK",
  },
  {
    title: "URL SECURITY",
    subtitle: "Know the Link Before You Click.",
    description:
      "Inspect suspicious payment links through our hybrid CatBoost + URLNet ensemble, OpenPhish threat intelligence, and CatBoost SHAP explanations.",
    to: "/url",
    icon: Link2,
    tag: "CATBOOST · URLNET · SHAP",
  },
  {
    title: "MESSAGE SECURITY",
    subtitle: "Read Between the Lines.",
    description:
      "Analyse SMS and chat messages using the trained multilingual transformer classifier to detect scam probability versus legitimate communication.",
    to: "/message",
    icon: MessageSquareText,
    tag: "MULTILINGUAL TRANSFORMER",
  },
  {
    title: "ABOUT UPI SHIELD",
    subtitle: "Understand the Intelligence Behind Your Protection.",
    description:
      "Explore the verified system architecture, CatBoost and URLNet models, QR decoding pipeline, and transparent risk assessment methodology.",
    to: "/about",
    icon: Cpu,
    tag: "ARCHITECTURE · ALGORITHMS",
  },
];

const WORKFLOW_STEPS = [
  {
    num: "01",
    title: "SUBMIT",
    description: "Enter a URL, upload a QR image, or provide a suspicious SMS or chat message.",
  },
  {
    num: "02",
    title: "ANALYSE",
    description:
      "The existing backend processes the input using the implemented decoding, feature extraction, and ML analysis pipeline.",
  },
  {
    num: "03",
    title: "GET RESULTS",
    description:
      "Receive the classification, risk assessment score, category, and available feature explanations.",
  },
];

const WHY_ITEMS = [
  {
    title: "Multi-Vector Input Coverage",
    detail: "Unified inspection across QR code images, web URLs, and multilingual text messages.",
    icon: Layers,
  },
  {
    title: "Machine-Learning Detection",
    detail: "Hybrid CatBoost + URLNet URL classification paired with a transformer-based message detector.",
    icon: Cpu,
  },
  {
    title: "Resilient QR Decoding",
    detail: "Multi-pass OpenCV and PyZbar decoding with quiet-zone padding and contrast preprocessing.",
    icon: QrCode,
  },
  {
    title: "Lexical & Structural URL Analysis",
    detail: "Evaluates domain structure, suspicious TLDs, IP hostnames, punycode, and brand-impersonation signals.",
    icon: Link2,
  },
  {
    title: "Structured Risk Assessment",
    detail: "Combines model probabilities, OpenPhish feed checks, and UPI URI validation into clear 0–100 risk bands.",
    icon: ShieldAlert,
  },
  {
    title: "Transparent Explainability",
    detail: "Provides CatBoost SHAP feature contributions for URLs and Shapley risk breakdowns for UPI payment QRs.",
    icon: Sparkles,
  },
];

export default function HomePage({ scans, apiState }) {
  const latestScan = scans[0] || null;

  return (
    <div className="pb-12">
      {/* SECTION A – HERO */}
      <section className="relative mx-auto flex min-h-[calc(100vh-5rem)] max-w-7xl items-center px-4 py-14 sm:px-6 lg:px-8">
        <div className="grid w-full items-center gap-12 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <div className="mb-5 inline-flex items-center gap-2.5 rounded-sm border border-[#21B8F3]/35 bg-[#0D1B2A]/75 px-3.5 py-1.5 font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#39D5E8] backdrop-blur-md">
              <span className="h-2 w-2 rounded-full bg-[#25D6A0] shadow-[0_0_10px_#25D6A0]" />
              AI-POWERED UPI FRAUD &amp; PHISHING DETECTION
            </div>

            <div className="font-display text-3xl leading-tight tracking-[0.06em] text-[#F5F8FC] sm:text-5xl lg:text-[3.35rem]">
              <LetterReveal text="UPI SHIELD" as="h1" delayPerChar={35} />
            </div>

            <p className="mt-3 font-tech text-lg font-bold uppercase tracking-[0.16em] text-[#25D6A0] sm:text-xl">
              FARS Fraud Detection
            </p>

            <p className="mt-4 font-tech text-lg font-medium tracking-wide text-[#21B8F3] sm:text-2xl">
              One Scan. One Second. One Step Ahead of Fraud.
            </p>

            <p className="mt-5 max-w-2xl text-base leading-relaxed text-[#9AAABD] sm:text-lg">
              Analyse suspicious QR codes, phishing URLs and fraudulent messages using intelligent
              threat detection. Stay informed before you make your next digital payment.
            </p>

            <div className="mt-9 flex flex-wrap items-center gap-4">
              <Link to="/qr" className="bevel-btn bevel-btn-primary px-7 py-3.5 text-sm">
                START SCANNING <ArrowRight size={16} />
              </Link>
              <a href="#how-it-works" className="bevel-btn bevel-btn-glass px-7 py-3.5 text-sm">
                HOW IT WORKS
              </a>
            </div>
          </div>

          {/* Compact Live Security Status Panel */}
          <div className="lg:col-span-5">
            <div className="hex-glass-panel rounded-xl p-6">
              <div className="flex items-center justify-between border-b border-[#96BEDC]/15 pb-4">
                <div className="flex items-center gap-2.5">
                  <Activity size={18} className="text-[#21B8F3]" />
                  <span className="font-tech text-xs font-semibold uppercase tracking-[0.18em] text-[#F5F8FC]">
                    Live Security Status
                  </span>
                </div>
                <span
                  className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-0.5 font-mono text-[11px] uppercase ${
                    apiState === "online"
                      ? "border-[#25D6A0]/40 bg-[#25D6A0]/15 text-[#25D6A0]"
                      : apiState === "offline"
                        ? "border-rose-400/40 bg-rose-500/15 text-rose-300"
                        : "border-[#21B8F3]/40 bg-[#21B8F3]/15 text-[#39D5E8]"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      apiState === "online"
                        ? "bg-[#25D6A0]"
                        : apiState === "offline"
                          ? "bg-rose-400"
                          : "bg-[#21B8F3] animate-pulse"
                    }`}
                  />
                  {apiState === "online"
                    ? "SYSTEM ONLINE"
                    : apiState === "offline"
                      ? "API OFFLINE"
                      : "CHECKING"}
                </span>
              </div>

              <div className="mt-5 rounded-lg border border-[#25D6A0]/30 bg-[#25D6A0]/10 p-4">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <span className="block font-tech text-[11px] uppercase tracking-wider text-[#25D6A0]">
                      Reported Hybrid Accuracy
                    </span>
                    <strong className="mt-1 block font-mono text-3xl font-bold text-[#25D6A0]">
                      95.02%
                    </strong>
                  </div>
                  <span className="font-mono text-[11px] text-[#9AAABD]">
                    CATBOOST + URLNET · n=9,998
                  </span>
                </div>
                <p className="mt-2 text-xs leading-relaxed text-[#9AAABD]">
                  Offline URL evaluation from supplied metrics, not an overall SMS or QR score.
                  URLNet is currently unavailable in the live Render runtime.
                </p>
              </div>

              <div className="mt-5 grid grid-cols-2 gap-3">
                <div className="rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/70 p-3.5">
                  <span className="block font-tech text-[11px] uppercase tracking-wider text-[#9AAABD]">
                    Session Scans
                  </span>
                  <strong className="mt-1 block font-mono text-xl text-[#F5F8FC]">
                    {scans.length}
                  </strong>
                </div>
                <div className="rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/70 p-3.5">
                  <span className="block font-tech text-[11px] uppercase tracking-wider text-[#9AAABD]">
                    Detection Status
                  </span>
                  <strong className="mt-1 block font-mono text-sm text-[#25D6A0]">
                    {apiState === "online" ? "ENGINE READY" : "STANDBY"}
                  </strong>
                </div>
              </div>

              <div className="mt-4 rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/70 p-4">
                <span className="block font-tech text-[11px] uppercase tracking-wider text-[#9AAABD]">
                  Scan Categories
                </span>
                <div className="mt-2.5 flex flex-wrap gap-2">
                  {["QR Payload", "Phishing URL", "SMS / Chat"].map((cat) => (
                    <span
                      key={cat}
                      className="rounded border border-[#21B8F3]/25 bg-[#0D1B2A] px-2.5 py-1 font-mono text-[11px] text-[#39D5E8]"
                    >
                      {cat}
                    </span>
                  ))}
                </div>
              </div>

              <div className="mt-4 rounded-lg border border-[#96BEDC]/15 bg-[#050B14]/70 p-4">
                <span className="block font-tech text-[11px] uppercase tracking-wider text-[#9AAABD]">
                  Recent Session Activity
                </span>
                {latestScan ? (
                  <div className="mt-2 flex items-center justify-between gap-3">
                    <div className="min-w-0">
                      <p className="truncate font-mono text-xs text-[#F5F8FC]">
                        [{latestScan.type}] {latestScan.inputSummary}
                      </p>
                      <span className="font-mono text-[11px] text-[#9AAABD]">
                        {new Date(latestScan.timestamp).toLocaleTimeString()}
                      </span>
                    </div>
                    <span className="shrink-0 rounded border border-[#21B8F3]/35 bg-[#21B8F3]/15 px-2 py-0.5 font-mono text-[11px] text-[#39D5E8]">
                      {latestScan.classification}
                    </span>
                  </div>
                ) : (
                  <p className="mt-2 font-mono text-xs text-[#9AAABD]">
                    No scans executed in this session yet.
                  </p>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION B – CYBER FRAUD STATISTICS */}
      <SectionReveal className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8">
        <div className="mb-10 flex flex-col justify-between gap-4 md:flex-row md:items-end">
          <div>
            <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#21B8F3]">
              VERIFIED THREAT LANDSCAPE · INDIA
            </span>
            <h2 className="mt-2 font-display text-2xl tracking-wide text-[#F5F8FC] sm:text-3xl">
              Cyber Fraud &amp; Digital Payment Statistics
            </h2>
          </div>
          <p className="max-w-md text-sm text-[#9AAABD]">
            Official figures from Indian regulatory and cyber-response institutions with reporting
            periods and primary sources.
          </p>
        </div>

        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {CYBER_STATS.map((stat) => (
            <article
              key={stat.id}
              className="hex-glass-panel hex-glass-panel-hover flex flex-col justify-between rounded-xl p-6"
            >
              <div>
                <span className="font-mono text-[11px] uppercase tracking-wider text-[#39D5E8]">
                  {stat.period}
                </span>
                <div className="mt-3 font-mono text-3xl font-bold tracking-tight text-[#F5F8FC]">
                  <AnimatedNumber
                    target={stat.target}
                    prefix={stat.prefix}
                    suffix={stat.suffix}
                    decimals={stat.decimals}
                  />
                </div>
                <p className="mt-2 text-sm font-medium text-[#F5F8FC]/90">{stat.label}</p>
              </div>
              <div className="mt-5 flex items-center justify-between border-t border-[#96BEDC]/15 pt-3 text-xs text-[#9AAABD]">
                <span className="truncate pr-2">{stat.source}</span>
                <a
                  href={stat.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex shrink-0 items-center gap-1 font-mono text-[11px] text-[#21B8F3] hover:text-[#39D5E8]"
                >
                  Source <ExternalLink size={11} />
                </a>
              </div>
            </article>
          ))}
        </div>
      </SectionReveal>

      {/* SECTION C – FOUR MAIN NAVIGATION FEATURES */}
      <SectionReveal className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8">
        <div className="mb-10">
          <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#25D6A0]">
            DETECTION MODULES
          </span>
          <h2 className="mt-2 font-display text-2xl tracking-wide text-[#F5F8FC] sm:text-3xl">
            Four Pillars of Protection
          </h2>
        </div>

        <div className="grid gap-6 md:grid-cols-2">
          {FEATURE_MODULES.map((feat) => {
            const Icon = feat.icon;
            return (
              <article
                key={feat.title}
                className="hex-glass-panel hex-glass-panel-hover group flex flex-col justify-between rounded-xl p-7"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="flex h-12 w-12 items-center justify-center rounded-lg border border-[#21B8F3]/35 bg-[#050B14]/80 text-[#21B8F3] transition-colors group-hover:border-[#25D6A0]/50 group-hover:text-[#25D6A0]">
                      <Icon size={22} />
                    </span>
                    <span className="font-mono text-[11px] tracking-wider text-[#9AAABD]">
                      {feat.tag}
                    </span>
                  </div>
                  <h3 className="mt-5 font-tech text-xl font-bold uppercase tracking-wider text-[#F5F8FC]">
                    {feat.title}
                  </h3>
                  <p className="mt-1 font-tech text-sm font-medium text-[#39D5E8]">
                    &ldquo;{feat.subtitle}&rdquo;
                  </p>
                  <p className="mt-3 text-sm leading-relaxed text-[#9AAABD]">
                    {feat.description}
                  </p>
                </div>

                <div className="mt-6">
                  <Link to={feat.to} className="bevel-btn bevel-btn-glass px-5 py-2.5 text-xs">
                    EXPLORE <ArrowRight size={14} />
                  </Link>
                </div>
              </article>
            );
          })}
        </div>
      </SectionReveal>

      {/* SECTION D – HOW UPI SHIELD WORKS */}
      <SectionReveal id="how-it-works" className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8">
        <div className="mb-10">
          <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#21B8F3]">
            ANALYSIS WORKFLOW
          </span>
          <h2 className="mt-2 font-display text-2xl tracking-wide text-[#F5F8FC] sm:text-3xl">
            How UPI Shield Works
          </h2>
        </div>

        <div className="relative grid gap-6 md:grid-cols-3">
          {/* Connector line on desktop */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute left-10 right-10 top-12 hidden h-px bg-gradient-to-r from-[#21B8F3]/50 via-[#39D5E8]/70 to-[#25D6A0]/50 md:block"
          />

          {WORKFLOW_STEPS.map((step) => (
            <div key={step.num} className="hex-glass-panel relative rounded-xl p-6">
              <div className="mb-5 flex items-center gap-3">
                <span className="relative z-10 flex h-11 w-11 items-center justify-center rounded-lg border border-[#21B8F3]/45 bg-[#050B14] font-mono text-sm font-bold text-[#21B8F3] shadow-[0_0_16px_rgba(33,184,243,0.2)]">
                  {step.num}
                </span>
                <span className="font-tech text-base font-bold uppercase tracking-widest text-[#F5F8FC]">
                  {step.title}
                </span>
              </div>
              <p className="text-sm leading-relaxed text-[#9AAABD]">{step.description}</p>
            </div>
          ))}
        </div>
      </SectionReveal>

      {/* SECTION E – WHY UPI SHIELD */}
      <SectionReveal className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8">
        <div className="mb-10">
          <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#25D6A0]">
            TECHNICAL CAPABILITIES
          </span>
          <h2 className="mt-2 font-display text-2xl tracking-wide text-[#F5F8FC] sm:text-3xl">
            Why UPI Shield
          </h2>
        </div>

        <div className="hex-glass-panel grid divide-y divide-[#96BEDC]/15 rounded-xl md:grid-cols-2 md:divide-x md:divide-y-0">
          {WHY_ITEMS.map((item, idx) => {
            const Icon = item.icon;
            return (
              <div
                key={item.title}
                className={`flex items-start gap-4 p-6 ${
                  idx >= 2 ? "md:border-t md:border-[#96BEDC]/15" : ""
                }`}
              >
                <span className="mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-[#96BEDC]/20 bg-[#050B14]/75 text-[#39D5E8]">
                  <Icon size={18} />
                </span>
                <div>
                  <h3 className="font-tech text-base font-semibold uppercase tracking-wider text-[#F5F8FC]">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-sm leading-relaxed text-[#9AAABD]">{item.detail}</p>
                </div>
              </div>
            );
          })}
        </div>
      </SectionReveal>

      {/* SECTION F – FINAL CALL TO ACTION */}
      <SectionReveal className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8">
        <div className="hex-glass-panel relative overflow-hidden rounded-2xl p-8 text-center sm:p-14">
          <div className="mx-auto max-w-2xl">
            <span className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-[0.2em] text-[#25D6A0]">
              <Shield size={14} /> Think Before You Pay. Scan Before You Trust.
            </span>
            <h2 className="mt-4 font-display text-2xl tracking-wide text-[#F5F8FC] sm:text-4xl">
              Your Next Payment Deserves a Second Look.
            </h2>
            <p className="mt-4 text-base text-[#9AAABD]">
              Check suspicious digital content before you trust it.
            </p>
            <div className="mt-8 flex flex-wrap justify-center gap-4">
              <Link to="/url" className="bevel-btn bevel-btn-primary px-8 py-3.5 text-sm">
                <ShieldCheck size={16} /> ANALYSE NOW
              </Link>
            </div>
          </div>
        </div>
      </SectionReveal>
    </div>
  );
}
