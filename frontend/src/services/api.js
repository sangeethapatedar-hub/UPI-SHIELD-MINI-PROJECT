import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "",
  timeout: 120000,
  headers: { Accept: "application/json" },
});

export async function checkApiHealth() {
  const { data } = await api.get("/health", { timeout: 10000 });
  return data;
}

export async function analyzeUrl(url) {
  const { data } = await api.post("/analyze-url", { url });
  return data;
}

export async function scanQr(file) {
  const body = new FormData();
  body.append("file", file);
  const { data } = await api.post("/scan-qr", body);
  return data;
}

export async function analyzeMessage(message) {
  const { data } = await api.post("/analyze-message", { message });
  return data;
}

export async function explainMessage(message) {
  const { data } = await api.post("/explain-message", { message });
  return data;
}

export function getApiError(error) {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
    }
    if (detail) return JSON.stringify(detail);
    if (error.code === "ECONNABORTED") {
      return "The analysis request timed out. Please try again.";
    }
    if (!error.response) {
      return "Could not reach the UPI Shield API. Check that the backend is running.";
    }
  }
  return error instanceof Error ? error.message : "The request failed.";
}
