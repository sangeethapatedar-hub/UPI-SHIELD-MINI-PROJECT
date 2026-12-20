import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  FileClock,
  LayoutDashboard,
  Link2,
  MessageSquareText,
  QrCode,
  Shield,
} from "lucide-react";

const navigation = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/url", label: "URL analysis", icon: Link2 },
  { to: "/qr", label: "QR analysis", icon: QrCode },
  { to: "/message", label: "Message analysis", icon: MessageSquareText },
  { to: "/history", label: "Scan history", icon: FileClock },
];

const pageNames = {
  "/": "Overview",
  "/url": "URL analysis",
  "/qr": "QR analysis",
  "/message": "Message analysis",
  "/history": "Scan history",
};

export default function Layout({ apiState, children }) {
  const location = useLocation();

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <NavLink to="/" className="brand">
          <span className="brand-mark"><Shield size={20} strokeWidth={2.2} /></span>
          <span className="brand-copy">
            <strong>UPI Shield</strong>
            <small>THREAT INTELLIGENCE</small>
          </span>
        </NavLink>

        <div className="nav-caption">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Primary navigation">
          {navigation.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} aria-label={label} title={label} className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}>
              <Icon size={18} strokeWidth={1.8} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="workspace-label">
            <span className="workspace-dot" />
            <span><strong>UPI Shield API</strong><small>Local environment</small></span>
          </div>
          <div className="sidebar-version">Security console <span>v1.0</span></div>
        </div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="breadcrumb"><span>Workspace</span><span className="crumb-slash">/</span><strong>{pageNames[location.pathname] || "Overview"}</strong></div>
          <div className={`api-indicator ${apiState}`}>
            <span className="status-dot" />
            <span>{apiState === "checking" ? "Connecting to API" : apiState === "online" ? "API connected" : "API unavailable"}</span>
          </div>
        </header>
        <main className="page-content">{children || <Outlet />}</main>
        <footer className="app-footer">
          <span><Activity size={13} /> Detection results are supplied by the connected UPI Shield backend.</span>
          <span>UPI Shield · Security Operations</span>
        </footer>
      </div>
    </div>
  );
}
