import { Suspense, lazy, useEffect, useState } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./layouts/Layout.jsx";
import { checkApiHealth } from "./services/api.js";
import { createScanRecord } from "./utils/scanHistory.js";

const HomePage = lazy(() => import("./pages/HomePage.jsx"));
const QrScanner = lazy(() => import("./pages/QrScanner.jsx"));
const UrlScanner = lazy(() => import("./pages/UrlScanner.jsx"));
const MessageScanner = lazy(() => import("./pages/MessageScanner.jsx"));
const AboutPage = lazy(() => import("./pages/AboutPage.jsx"));

export default function App() {
  const [scans, setScans] = useState([]);
  const [apiState, setApiState] = useState("checking");

  useEffect(() => {
    let active = true;
    checkApiHealth()
      .then(() => {
        if (active) setApiState("online");
      })
      .catch(() => {
        if (active) setApiState("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  function recordScan(type, input, result) {
    setScans((current) => [createScanRecord(type, input, result), ...current]);
  }

  return (
    <Layout apiState={apiState}>
      <Suspense
        fallback={
          <div className="mx-auto max-w-5xl px-4 py-16">
            <div className="hex-glass-panel flex items-center gap-4 rounded-xl p-6">
              <span className="h-3 w-3 rounded-full bg-[#21B8F3] animate-ping" />
              <div>
                <strong className="block font-tech text-sm uppercase tracking-wider text-[#F5F8FC]">
                  Loading Module
                </strong>
                <span className="text-xs text-[#9AAABD]">
                  Initializing UPI Shield security interface...
                </span>
              </div>
            </div>
          </div>
        }
      >
        <Routes>
          <Route path="/" element={<HomePage scans={scans} apiState={apiState} />} />
          <Route path="/qr" element={<QrScanner onScan={recordScan} />} />
          <Route path="/url" element={<UrlScanner onScan={recordScan} />} />
          <Route path="/message" element={<MessageScanner onScan={recordScan} />} />
          <Route path="/about" element={<AboutPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </Layout>
  );
}
