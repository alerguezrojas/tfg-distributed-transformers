import { defineConfig } from "@playwright/test";

// Browser tests (e2e/): the built web (`pnpm build`) in the installed Chrome, so no browser is downloaded.
// The tests that write to the throwaway project (e2e/server.py) are all in flows.e2e.ts, one after another.
const PORT = 8698;

export default defineConfig({
  testDir: "e2e",
  testMatch: "*.e2e.ts",
  workers: 3,
  timeout: 60_000, // the first page of a run or of Launch waits while its model is profiled with torch
  reporter: "list",
  use: { baseURL: `http://127.0.0.1:${PORT}`, channel: "chrome", locale: "en-US", trace: "retain-on-failure" },
  webServer: {
    command: `"\${PYTHON:-../.venv/bin/python}" e2e/server.py ${PORT}`,
    url: `http://127.0.0.1:${PORT}/api/runs`,
    timeout: 180_000, // it reads all the runs before it answers
    gracefulShutdown: { signal: "SIGTERM", timeout: 5000 },
  },
});
