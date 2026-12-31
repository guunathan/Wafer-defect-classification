import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// ตอนใช้ `npm run dev` ให้ส่งคำขอข้อมูลต่อไปที่ FastAPI
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000", "/image": "http://127.0.0.1:8000" } },
});
