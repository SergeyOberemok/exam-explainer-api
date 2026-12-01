import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import tailwindcss from "@tailwindcss/vite";

// The build goes straight into the package, where `app.frontend("/evaluate/ui", ...)` serves it.
const API = process.env.API_URL || "http://127.0.0.1:8000";

export default defineConfig({
  base: "/evaluate/ui/",
  plugins: [svelte(), tailwindcss()],
  build: {
    outDir: "../src/claude_exam/api/static/evaluate",
    emptyOutDir: true,
    chunkSizeWarningLimit: 1500, // mermaid, loaded on first diagram
  },
  server: {
    proxy: {
      "/evaluate/options": API,
      "/evaluate/questions": API,
      "/v1": API,
    },
  },
});
