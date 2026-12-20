import { useEffect, useState } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { ArrowUp, Menu, ShieldCheck, X } from "lucide-react";
import HexGlassBackground from "../components/HexGlassBackground.jsx";

const NAV_ITEMS = [
  { to: "/qr", label: "QR CODE" },
  { to: "/url", label: "URL" },
  { to: "/message", label: "TEXT MESSAGE" },
  { to: "/about", label: "ABOUT" },
];

export default function Layout({ apiState, children }) {
  const { pathname } = useLocation();
  const [scrolled, setScrolled] = useState(false);
  const [scrollProgress, setScrollProgress] = useState(0);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    setMobileOpen(false);
    window.scrollTo({ top: 0, behavior: "auto" });
  }, [pathname]);

  useEffect(() => {
    function onScroll() {
      const y = window.scrollY;
      setScrolled(y > 24);
      const docHeight = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      setScrollProgress(Math.min(1, Math.max(0, y / docHeight)));
    }
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (mobileOpen) {
      document.body.style.overflow = "hidden";
    } else {
      document.body.style.overflow = "";
    }
    return () => {
      document.body.style.overflow = "";
    };
  }, [mobileOpen]);

  const bgIntensity = pathname === "/" ? 1.05 : 0.78;
  const circumference = 2 * Math.PI * 18;
  const strokeOffset = circumference * (1 - scrollProgress);

  return (
    <div className="relative min-h-screen bg-[#050B14] text-[#F5F8FC]">
      <HexGlassBackground intensity={bgIntensity} />

      {/* Top Navigation */}
      <header
        className={`fixed inset-x-0 top-0 z-40 transition-all duration-300 ${
          scrolled
            ? "border-b border-[#96BEDC]/15 bg-[#050B14]/85 shadow-[0_12px_36px_rgba(2,6,14,0.65)] backdrop-blur-xl"
            : "border-b border-transparent bg-transparent"
        }`}
      >
        <div className="mx-auto flex h-20 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <Link
            to="/"
            className="group flex items-center gap-3 focus:outline-none"
            aria-label="UPI Shield Home"
          >
            <span className="flex h-10 w-10 items-center justify-center rounded-lg border border-[#21B8F3]/40 bg-[#0D1B2A]/80 text-[#21B8F3] shadow-[0_0_18px_rgba(33,184,243,0.2)] transition-all group-hover:border-[#39D5E8] group-hover:text-[#39D5E8] group-hover:shadow-[0_0_24px_rgba(57,213,232,0.35)]">
              <ShieldCheck size={22} />
            </span>
            <div>
              <span className="block font-display text-sm tracking-[0.14em] text-[#F5F8FC] sm:text-base">
                UPI SHIELD
              </span>
              <span className="block font-mono text-[10px] tracking-[0.18em] text-[#9AAABD]">
                THREAT INTELLIGENCE
              </span>
            </div>
          </Link>

          {/* Desktop 4 Primary Nav Buttons */}
          <nav aria-label="Primary Navigation" className="hidden items-center gap-2.5 md:flex">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  `bevel-btn px-4 py-2 text-xs ${
                    isActive ? "bevel-btn-active" : "bevel-btn-glass"
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          {/* Mobile Menu Trigger */}
          <button
            type="button"
            onClick={() => setMobileOpen((open) => !open)}
            aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileOpen}
            className="bevel-btn bevel-btn-glass p-2.5 md:hidden"
          >
            {mobileOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </header>

      {/* Full-Screen Glass Navigation on Mobile */}
      {mobileOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Mobile Navigation"
          className="fixed inset-0 z-50 flex flex-col justify-between bg-[#050B14]/92 p-6 backdrop-blur-2xl md:hidden"
        >
          <div className="flex items-center justify-between">
            <Link
              to="/"
              onClick={() => setMobileOpen(false)}
              className="flex items-center gap-3"
            >
              <span className="flex h-10 w-10 items-center justify-center rounded-lg border border-[#21B8F3]/40 bg-[#0D1B2A] text-[#21B8F3]">
                <ShieldCheck size={22} />
              </span>
              <span className="font-display text-base tracking-[0.14em] text-[#F5F8FC]">
                UPI SHIELD
              </span>
            </Link>
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              aria-label="Close navigation menu"
              className="bevel-btn bevel-btn-glass p-2.5"
            >
              <X size={20} />
            </button>
          </div>

          <nav className="my-auto flex flex-col gap-4">
            {NAV_ITEMS.map((item, idx) => (
              <NavLink
                key={item.to}
                to={item.to}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `bevel-btn justify-between px-6 py-4 text-sm ${
                    isActive ? "bevel-btn-active" : "bevel-btn-glass"
                  }`
                }
              >
                <span>{item.label}</span>
                <span className="font-mono text-xs text-[#9AAABD]">0{idx + 1}</span>
              </NavLink>
            ))}
          </nav>

          <div className="border-t border-[#96BEDC]/15 pt-4 font-mono text-xs text-[#9AAABD]">
            API STATUS:{" "}
            <span
              className={
                apiState === "online"
                  ? "text-[#25D6A0]"
                  : apiState === "offline"
                    ? "text-rose-400"
                    : "text-[#21B8F3]"
              }
            >
              {apiState.toUpperCase()}
            </span>
          </div>
        </div>
      )}

      {/* Main Content */}
      <main key={pathname} className="page-enter relative z-10 pt-20">
        {children}
      </main>

      {/* Footer */}
      <footer className="relative z-10 mt-20 border-t border-[#96BEDC]/15 bg-[#050B14]/85 backdrop-blur-xl">
        <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
          <div className="grid gap-8 md:grid-cols-12">
            <div className="md:col-span-6">
              <Link to="/" className="inline-flex items-center gap-3">
                <span className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#21B8F3]/35 bg-[#0D1B2A] text-[#21B8F3]">
                  <ShieldCheck size={18} />
                </span>
                <span className="font-display text-sm tracking-[0.14em] text-[#F5F8FC]">
                  UPI SHIELD
                </span>
              </Link>
              <p className="mt-4 max-w-md text-sm leading-relaxed text-[#9AAABD]">
                AI-Powered UPI Fraud and Phishing Detection Platform. Think Before You Pay. Scan
                Before You Trust.
              </p>
              <div className="mt-4 inline-flex items-center gap-2 rounded border border-[#96BEDC]/15 bg-[#0D1B2A]/60 px-3 py-1.5 font-mono text-xs text-[#9AAABD]">
                <span
                  className={`h-2 w-2 rounded-full ${
                    apiState === "online"
                      ? "bg-[#25D6A0] shadow-[0_0_8px_#25D6A0]"
                      : apiState === "offline"
                        ? "bg-rose-400"
                        : "bg-[#21B8F3] animate-pulse"
                  }`}
                />
                BACKEND API: {apiState.toUpperCase()}
              </div>
            </div>

            <div className="md:col-span-3">
              <h3 className="font-tech text-xs font-semibold uppercase tracking-[0.18em] text-[#F5F8FC]">
                Scanners &amp; Info
              </h3>
              <ul className="mt-4 space-y-2.5 text-sm text-[#9AAABD]">
                <li>
                  <Link to="/qr" className="transition hover:text-[#21B8F3]">
                    QR Code Scanner
                  </Link>
                </li>
                <li>
                  <Link to="/url" className="transition hover:text-[#21B8F3]">
                    URL Scanner
                  </Link>
                </li>
                <li>
                  <Link to="/message" className="transition hover:text-[#21B8F3]">
                    Message Scanner
                  </Link>
                </li>
                <li>
                  <Link to="/about" className="transition hover:text-[#21B8F3]">
                    About &amp; Architecture
                  </Link>
                </li>
              </ul>
            </div>

            <div className="md:col-span-3">
              <h3 className="font-tech text-xs font-semibold uppercase tracking-[0.18em] text-[#F5F8FC]">
                Project Information
              </h3>
              <p className="mt-4 text-xs leading-relaxed text-[#9AAABD]">
                Built with FastAPI, CatBoost, URLNet (PyTorch), SHAP, OpenCV, PyZbar, and a
                multilingual transformer classifier for digital payment threat analysis.
              </p>
            </div>
          </div>

          <div className="mt-10 flex flex-col items-start justify-between gap-3 border-t border-[#96BEDC]/10 pt-6 font-mono text-xs text-[#9AAABD]/80 sm:flex-row sm:items-center">
            <span>© {new Date().getFullYear()} UPI SHIELD. All rights reserved.</span>
            <span>One Scan. One Second. One Step Ahead of Fraud.</span>
          </div>
        </div>
      </footer>

      {/* Back to Top with Scroll Progress */}
      {scrolled && (
        <button
          type="button"
          onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
          aria-label="Back to top"
          className="fixed bottom-6 right-6 z-40 flex h-12 w-12 items-center justify-center rounded-full border border-[#21B8F3]/35 bg-[#0D1B2A]/85 text-[#F5F8FC] shadow-[0_0_24px_rgba(33,184,243,0.22)] backdrop-blur-md transition hover:border-[#39D5E8] hover:text-[#39D5E8]"
        >
          <svg className="absolute inset-0 h-full w-full -rotate-90" viewBox="0 0 44 44">
            <circle
              cx="22"
              cy="22"
              r="18"
              fill="none"
              stroke="rgba(150, 190, 220, 0.14)"
              strokeWidth="2.5"
            />
            <circle
              cx="22"
              cy="22"
              r="18"
              fill="none"
              stroke="#21B8F3"
              strokeWidth="2.5"
              strokeDasharray={circumference}
              strokeDashoffset={strokeOffset}
              strokeLinecap="round"
            />
          </svg>
          <ArrowUp size={16} className="relative z-10" />
        </button>
      )}
    </div>
  );
}
