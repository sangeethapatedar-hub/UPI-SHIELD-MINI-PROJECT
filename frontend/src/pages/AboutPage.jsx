import {
  ArrowDown,
  ArrowRight,
  Cpu,
  Layers,
  MessageSquareText,
  QrCode,
  Shield,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { Link } from "react-router-dom";
import { SectionReveal } from "../components/MotionPrimitives.jsx";
import { PageHeader } from "../components/Shared.jsx";

const TECH_STACK = [
  { name: "Python & FastAPI", desc: "Asynchronous REST API serving /scan-qr, /analyze-url, and /analyze-message." },
  { name: "React & Vite", desc: "Modular SPA frontend with Tailwind CSS and custom Hexwall-inspired glass canvas." },
  { name: "CatBoost", desc: "Gradient-boosted decision trees trained on lexical and structural URL features." },
  { name: "URLNet (PyTorch)", desc: "Deep-learning CNN combining character-level and word-level URL embeddings." },
  { name: "SHAP", desc: "TreeExplainer feature attributions for CatBoost URLs and exact Shapley values for UPI QRs." },
  { name: "LIME", desc: "On-demand local word-level explanations for MuRIL message predictions." },
  { name: "OpenCV & PyZbar", desc: "Multi-pass QR image decoding with quiet-zone padding and adaptive thresholding." },
  { name: "Transformers (MuRIL)", desc: "Sequence classification model for multilingual SMS/chat scam detection." },
  { name: "OpenPhish Feed", desc: "Threat-intelligence URL lookup integrated into the URL analysis pipeline." },
];

const ARCHITECTURE_STEPS = [
  { title: "User Input", sub: "QR Image · Suspicious URL · SMS / Chat Text" },
  {
    title: "Input Processing",
    sub: "QR: OpenCV / PyZbar Decode -> Website URL or UPI URI | URL: Normalization | Message: Tokenization",
  },
  {
    title: "Feature Extraction",
    sub: "Lexical & Structural URL Features (TLD, IP, Punycode, Brand) · Char/Word Sequences · UPI Field Checks",
  },
  {
    title: "Machine Learning & Rule Classification",
    sub: "Hybrid CatBoost (0.80) + URLNet (0.20) · MuRIL Multilingual Transformer · UPI Rule Engine",
  },
  {
    title: "Risk Assessment & Explainability",
    sub: "0–100 Risk Banding (LOW / MEDIUM / HIGH) · OpenPhish Check · CatBoost / UPI SHAP",
  },
  {
    title: "Detection Result",
    sub: "Classification, Probabilities, Risk Category, Reasons & Recommendations",
  },
];

export default function AboutPage() {
  return (
    <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6 lg:px-8">
      <PageHeader
        eyebrow="ABOUT UPI SHIELD / ARCHITECTURE & ALGORITHMS"
        title="Understand the Intelligence Behind Your Protection"
        description="A transparent technical overview of the verified machine-learning models, QR decoding pipeline, and risk-assessment logic implemented in UPI Shield."
      />

      {/* SECTION A – OUR MISSION */}
      <SectionReveal className="hex-glass-panel rounded-2xl p-6 sm:p-8">
        <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#21B8F3]">
          OUR MISSION
        </span>
        <h2 className="mt-2 font-display text-xl text-[#F5F8FC] sm:text-2xl">
          Making Digital Payments Safer Through Intelligent Threat Detection.
        </h2>
        <p className="mt-4 text-sm leading-relaxed text-[#9AAABD] sm:text-base">
          Digital payment adoption has made instant transfers effortless, but it has also expanded the
          attack surface for QR code tampering, phishing URLs, fake payment links, fraudulent SMS
          alerts, and social engineering. UPI Shield is designed to inspect these suspicious inputs
          before a user clicks a link or authorizes a payment.
        </p>
      </SectionReveal>

      {/* SECTION B – SYSTEM ARCHITECTURE */}
      <SectionReveal className="mt-12">
        <div className="mb-6">
          <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#39D5E8]">
            SYSTEM ARCHITECTURE
          </span>
          <h2 className="mt-2 font-display text-xl text-[#F5F8FC] sm:text-2xl">
            End-to-End Detection Pipeline
          </h2>
        </div>

        <div className="space-y-3">
          {ARCHITECTURE_STEPS.map((step, idx) => (
            <div key={step.title} className="flex flex-col items-center">
              <div className="hex-glass-panel hex-glass-panel-hover w-full rounded-xl p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-tech text-sm font-bold uppercase tracking-wider text-[#F5F8FC]">
                    0{idx + 1} · {step.title}
                  </span>
                  <span className="font-mono text-[11px] text-[#21B8F3]">STAGE {idx + 1}</span>
                </div>
                <p className="mt-1.5 font-mono text-xs leading-relaxed text-[#9AAABD]">
                  {step.sub}
                </p>
              </div>
              {idx < ARCHITECTURE_STEPS.length - 1 && (
                <ArrowDown size={18} className="my-1.5 text-[#21B8F3]/70" />
              )}
            </div>
          ))}
        </div>
      </SectionReveal>

      {/* SECTION C – IMPLEMENTED ALGORITHMS */}
      <SectionReveal className="mt-14">
        <div className="mb-6">
          <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#25D6A0]">
            IMPLEMENTED ALGORITHMS
          </span>
          <h2 className="mt-2 font-display text-xl text-[#F5F8FC] sm:text-2xl">
            Verified Models &amp; Detection Components
          </h2>
        </div>

        <div className="grid gap-6 md:grid-cols-2">
          <article className="hex-glass-panel rounded-xl p-6">
            <div className="flex items-center gap-2.5 font-tech text-base font-bold uppercase tracking-wider text-[#F5F8FC]">
              <Cpu size={18} className="text-[#21B8F3]" /> CatBoost URL Classifier
            </div>
            <p className="mt-3 text-sm leading-relaxed text-[#9AAABD]">
              CatBoost is a gradient-boosted decision-tree algorithm evaluated over lexical and
              structural URL features—such as suspicious TLDs, free-hosting patterns, IP hostnames,
              punycode encoding, double hyphens, and brand-impersonation signals.
            </p>
          </article>

          <article className="hex-glass-panel rounded-xl p-6">
            <div className="flex items-center gap-2.5 font-tech text-base font-bold uppercase tracking-wider text-[#F5F8FC]">
              <Layers size={18} className="text-[#39D5E8]" /> URLNet (PyTorch CNN)
            </div>
            <p className="mt-3 text-sm leading-relaxed text-[#9AAABD]">
              URLNet is a deep-learning convolutional neural network featuring dual character-level
              (kernel sizes 3, 4, 5) and word-level (kernel sizes 2, 3, 4) 1D convolution branches
              fused into a binary classifier to capture raw URL character and token patterns.
            </p>
          </article>

          <article className="hex-glass-panel rounded-xl p-6">
            <div className="flex items-center gap-2.5 font-tech text-base font-bold uppercase tracking-wider text-[#F5F8FC]">
              <Shield size={18} className="text-[#25D6A0]" /> Hybrid Ensemble &amp; SHAP
            </div>
            <p className="mt-3 text-sm leading-relaxed text-[#9AAABD]">
              The hybrid URL classifier combines CatBoost and URLNet probabilities (configured with
              weights 0.80 CatBoost / 0.20 URLNet and an ensemble threshold of 0.47).{" "}
              <code className="text-[#39D5E8]">shap.TreeExplainer</code> explains CatBoost feature
              contributions—not URLNet or the ensemble.
            </p>
          </article>

          <article className="hex-glass-panel rounded-xl p-6">
            <div className="flex items-center gap-2.5 font-tech text-base font-bold uppercase tracking-wider text-[#F5F8FC]">
              <QrCode size={18} className="text-[#21B8F3]" /> QR Analysis Pipeline
            </div>
            <p className="mt-3 text-sm leading-relaxed text-[#9AAABD]">
              QR images are decoded using OpenCV and PyZbar across multiple preprocessing passes
              (quiet-zone padding, Otsu/adaptive thresholding). Website QRs route to the hybrid URL
              pipeline; UPI payment QRs undergo rule-based URI validation with exact Shapley
              contributions.
            </p>
          </article>

          <article className="hex-glass-panel rounded-xl p-6">
            <div className="flex items-center gap-2.5 font-tech text-base font-bold uppercase tracking-wider text-[#F5F8FC]">
              <MessageSquareText size={18} className="text-[#39D5E8]" /> MuRIL Message Classifier
            </div>
            <p className="mt-3 text-sm leading-relaxed text-[#9AAABD]">
              The fine-tuned MuRIL transformer classifies messages as scam or ham and returns both
              class probabilities. It supports multilingual SMS and chat detection; the displayed
              risk band is a heuristic based on scam probability.
            </p>
          </article>

          <article className="hex-glass-panel rounded-xl p-6">
            <div className="flex items-center gap-2.5 font-tech text-base font-bold uppercase tracking-wider text-[#F5F8FC]">
              <Sparkles size={18} className="text-[#25D6A0]" /> LIME Message Explanations
            </div>
            <p className="mt-3 text-sm leading-relaxed text-[#9AAABD]">
              LIME runs on demand for a message prediction and highlights words that locally
              support or oppose the predicted class. These approximate feature contributions help
              interpret a model result; they are not proof that a message is safe or fraudulent.
            </p>
          </article>
        </div>

        <div className="mt-5 rounded-xl border border-[#96BEDC]/15 bg-[#0D1B2A]/60 p-4 font-mono text-xs text-[#9AAABD]">
          Scope note: Autoencoder anomaly scoring is not part of the active prediction APIs, and
          UPI QR risk scoring does not verify recipient identity with banking servers.
        </div>
      </SectionReveal>

      {/* SECTION D – TECHNOLOGY STACK */}
      <SectionReveal className="mt-14">
        <div className="mb-6">
          <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#21B8F3]">
            TECHNOLOGY STACK
          </span>
          <h2 className="mt-2 font-display text-xl text-[#F5F8FC] sm:text-2xl">
            Verified Project Dependencies
          </h2>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {TECH_STACK.map((tech) => (
            <div key={tech.name} className="hex-glass-panel rounded-xl p-5">
              <strong className="font-tech text-sm uppercase tracking-wider text-[#39D5E8]">
                {tech.name}
              </strong>
              <p className="mt-2 text-xs leading-relaxed text-[#9AAABD]">{tech.desc}</p>
            </div>
          ))}
        </div>
      </SectionReveal>

      {/* SECTION E – HOW RISK IS ASSESSED */}
      <SectionReveal className="mt-14 hex-glass-panel rounded-2xl p-6 sm:p-8">
        <span className="font-tech text-xs font-semibold uppercase tracking-[0.2em] text-[#25D6A0]">
          RISK ASSESSMENT
        </span>
        <h2 className="mt-2 font-display text-xl text-[#F5F8FC] sm:text-2xl">
          Input Analysis → Model Prediction → Risk Assessment → Final Result
        </h2>
        <p className="mt-3 text-sm leading-relaxed text-[#9AAABD]">
          URL risk assessment converts the hybrid phishing probability into a 0–100 score (adding
          +15 if strict DNS/IDNA hostname validation fails, or overriding to 100 / HIGH if matched
          in OpenPhish). Scores are categorized as <code className="text-[#25D6A0]">LOW (&lt; 30)</code>,{" "}
          <code className="text-amber-300">MEDIUM (30–69)</code>, and{" "}
          <code className="text-rose-300">HIGH (≥ 70)</code>.
        </p>
      </SectionReveal>

      {/* SECTION F – OUR OBJECTIVE */}
      <SectionReveal className="mt-12 hex-glass-panel rounded-2xl p-8 text-center">
        <span className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-[0.2em] text-[#39D5E8]">
          <ShieldCheck size={15} /> OUR OBJECTIVE
        </span>
        <h2 className="mt-3 font-display text-xl text-[#F5F8FC] sm:text-2xl">
          &ldquo;Building a safer digital payment experience through intelligent detection,
          transparency and awareness.&rdquo;
        </h2>
        <div className="mt-6 flex flex-wrap justify-center gap-4">
          <Link to="/qr" className="bevel-btn bevel-btn-primary px-6 py-3 text-xs">
            TRY QR SCANNER <ArrowRight size={14} />
          </Link>
          <Link to="/url" className="bevel-btn bevel-btn-glass px-6 py-3 text-xs">
            TRY URL SCANNER
          </Link>
        </div>
      </SectionReveal>
    </div>
  );
}
