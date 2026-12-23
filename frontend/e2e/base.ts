import { expect, test as base } from "@playwright/test";

export const PANDA = ["21112026_115012", "21112026_110930"] as const;
/** The synthetic run with monitor and radiograph (tests/fixtures/make_xray_run.py). */
export const INSPECTED = "08122026_100000";

/** Fails if the page logs an error, throws or gets a 5xx: what the tests with jsdom cannot see (CSP, WebGL, charts). */
export const test = base.extend<{ problems: string[] }>({
  problems: [
    async ({ page }, use) => {
      const problems: string[] = [];
      page.on("console", (m) => m.type() === "error" && problems.push(`console: ${m.text()}`));
      page.on("pageerror", (e) => problems.push(`exception: ${e.message}`));
      page.on("response", (r) => r.status() >= 500 && problems.push(`${r.status()}: ${r.url()}`));
      await use(problems);
      expect(problems).toEqual([]);
    },
    { auto: true },
  ],
});
export { expect };
