import { Suspense, lazy, useEffect, useState } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./layouts/Layout.jsx";
import { checkApiHealth } from "./services/api.js";
import { createScanRecord } from "./utils/scanHistory.js";

const Overview = lazy(() => import("./pages/Overview.jsx"));
const UrlScanner = lazy(() => import("./pages/UrlScanner.jsx"));
const QrScanner = lazy(() => import("./pages/QrScanner.jsx"));
const MessageScanner = lazy(() => import("./pages/MessageScanner.jsx"));
const History = lazy(() => import("./pages/History.jsx"));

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
      <Suspense fallback={<div className="loading-panel"><span className="loading-indicator" /><div><strong>Loading workspace</strong><span>Opening the selected analysis tool.</span></div></div>}>
        <Routes>
          <Route path="/" element={<Overview scans={scans} apiState={apiState} />} />
          <Route path="/url" element={<UrlScanner onScan={recordScan} />} />
          <Route path="/qr" element={<QrScanner onScan={recordScan} />} />
          <Route path="/message" element={<MessageScanner onScan={recordScan} />} />
          <Route path="/history" element={<History scans={scans} />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </Layout>
  );
}
