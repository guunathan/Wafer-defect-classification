import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// ตั้งค่า Vite และส่งคำขอ API ไปที่ FastAPI
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000", "/image": "http://127.0.0.1:8000" } },
});
