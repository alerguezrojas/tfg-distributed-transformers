/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { readFileSync } from "node:fs";
import { defineConfig } from "vite";

// The project version (pyproject.toml) is shown in the sidebar.
const version = /^version\s*=\s*"([^"]+)"/m.exec(readFileSync(new URL("../pyproject.toml", import.meta.url), "utf8"))?.[1] ?? "dev";

// In development Vite serves the UI and proxies /api to the backend (`paravit web`, port 8600).
export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    // `paravit web` reads it to know whether the built frontend is of the version of the code.
    { name: "version", generateBundle() { this.emitFile({ type: "asset", fileName: "version.txt", source: version }); } },
  ],
  define: { __APP_VERSION__: JSON.stringify(version) },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8600" },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: false,
  },
});
