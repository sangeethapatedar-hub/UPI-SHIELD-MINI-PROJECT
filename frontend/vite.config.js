import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/analyze-url": "http://127.0.0.1:8000",
      "/scan-qr": "http://127.0.0.1:8000",
      "/analyze-message": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
});
