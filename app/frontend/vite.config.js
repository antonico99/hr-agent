import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Building into app/backend/static lets the FastAPI service serve the compiled
// frontend directly, keeping this a single free-tier-compatible deployment
// (web app + agent orchestrator + MCP + RAG index all in one Render/Railway service).
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../backend/static",
    emptyOutDir: true,
  },
  server: {
    port: 5173,
  },
});
