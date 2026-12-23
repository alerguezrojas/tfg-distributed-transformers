import { expect, INSPECTED, PANDA, test } from "./base";

const PAGES = [
  "/",
  "/runs",
  `/runs/${PANDA[0]}`,
  `/runs/${PANDA[0]}/training`,
  `/runs/${PANDA[0]}/log`,
  `/runs/${INSPECTED}`,
  `/runs/${INSPECTED}/training`,
  `/runs/${INSPECTED}/errors`,
  `/runs/${INSPECTED}/inside`,
  "/live",
  `/compare?runs=${PANDA.join(",")}`,
  "/launch",
  "/launch?view=benchmark",
  "/predictor",
  "/predictor?view=benchmark",
  "/datasets",
  "/datasets/panda",
  "/models",
  "/disk",
];
const SCREENS = [
  { name: "desktop, light", viewport: { width: 1366, height: 900 }, colorScheme: "light" },
  { name: "phone, dark", viewport: { width: 390, height: 844 }, colorScheme: "dark" },
] as const;

test.describe.configure({ mode: "parallel" }); // they only read

for (const { name, ...screen } of SCREENS) {
  test.describe(name, () => {
    test.use(screen);
    for (const path of PAGES) {
      test(`${path} draws without errors or sideways scroll`, async ({ page }) => {
        await page.goto(path, { waitUntil: "networkidle" });
        await expect(page.getByRole("heading").first()).toBeVisible();
        await expect(page.getByRole("alert")).toHaveCount(0);
        expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
      });
    }
  });
}
