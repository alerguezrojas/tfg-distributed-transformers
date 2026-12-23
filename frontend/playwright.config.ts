import { defineConfig } from "@playwright/test";

// Browser tests (e2e/): the built web (`pnpm build`) in the installed Chrome, so no browser is downloaded.
// The tests that write to the throwaway project (e2e/server.py) are all in flows.e2e.ts, one after another.
const PORT = 8698;

export default defineConfig({
  testDir: "e2e",
  testMatch: "*.e2e.ts",
  workers: 3,
  timeout: 60_000, // the first pages wait for the index of all the runs
  reporter: "list",
  use: { baseURL: `http://127.0.0.1:${PORT}`, channel: "chrome", locale: "en-US", trace: "retain-on-failure" },
  webServer: {
    command: `"\${PYTHON:-../.venv/bin/python}" e2e/server.py ${PORT}`,
    url: `http://127.0.0.1:${PORT}/api/runs`,
    timeout: 90_000,
    gracefulShutdown: { signal: "SIGTERM", timeout: 5000 },
  },
});
