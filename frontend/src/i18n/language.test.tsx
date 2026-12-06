import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import { compareView, speedupView } from "../test/compareFixtures";
import { layerStudy, runAlerts, runDetail, runLayers, runLog, runRow, trainingView } from "../test/fixtures";
import { benchmark, estimate, options, prediction, quality, runPredictions, scaling } from "../test/predictorFixtures";
import { en } from "./en";
import { es } from "./es";
import { LangProvider, getLang, setCurrentLang } from "./index";

// ECharts needs a canvas, which jsdom does not have: the options are checked in the chart tests.
vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ID = "01122026_100000";
const ROWS = [
  runRow({ id: "r1", title: "vit_base_patch16_224, ddp, AMP (29 Nov 10:00)", model: "vit_base_patch16_224", mode: "ddp", dataset: "panda", env: "kaggle", started_at: "2026-11-29T10:00:00", metric_name: "QWK", best_val: 0.826 }),
  runRow({ id: "r2", title: "vit_base_patch16_224, ddp, AMP, seed 43 (29 Nov 11:00)", model: "vit_base_patch16_224", mode: "ddp", dataset: "panda", env: "kaggle", started_at: "2026-11-29T11:00:00", metric_name: "QWK", best_val: 0.824 }),
  runRow({ id: "r3", title: "swin_tiny_patch4_window7_224, AMP (29 Nov 12:00)", model: "swin_tiny_patch4_window7_224", dataset: "panda", env: "verode", started_at: "2026-11-29T12:00:00", metric_name: "QWK", best_val: 0.806 }),
  runRow({ id: ID }),
];

const API: Record<string, unknown> = {
  "/api/runs": ROWS,
  [`/api/runs/${ID}`]: runDetail(),
  [`/api/runs/${ID}/training`]: trainingView(),
  [`/api/runs/${ID}/log`]: runLog(),
  [`/api/runs/${ID}/layers`]: runLayers(),
  [`/api/runs/${ID}/layer-study`]: layerStudy(),
  [`/api/runs/${ID}/alerts`]: runAlerts(),
  "/api/compare": compareView(),
  "/api/compare/speedup": speedupView(),
  "/api/predictor/options": options(),
  "/api/predictor/estimate": estimate(),
  "/api/predictor/quality": quality(),
  "/api/predictor/scaling": scaling(),
  "/api/predictor/benchmarks": [{ id: "b1", label: "vit_base on Tesla T4", env: "kaggle", model: "vit_base_patch16_224", gpu: "Tesla T4" }],
  "/api/predictor/benchmarks/b1": benchmark(),
  "/api/predictor/runs": runPredictions([prediction("r1")]),
};

let sent: { url: string; lang: string | null }[] = [];

function mockApi() {
  sent = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      sent.push({ url: input, lang: headers.get("X-Paravit-Lang") });
      const hit = API[new URL(input, "http://localhost").pathname];
      if (hit === undefined) return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      return new Response(JSON.stringify(hit), { status: 200 });
    }),
  );
}

function renderAt(path: string) {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 10_000, refetchOnWindowFocus: false } });
  return render(
    <ThemeProvider>
      <Providers client={client}>
        <LangProvider>
          <MemoryRouter initialEntries={[path]}>
            <AppRoutes />
          </MemoryRouter>
        </LangProvider>
      </Providers>
    </ThemeProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  setCurrentLang("en");
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  mockApi();
});
afterEach(() => {
  vi.unstubAllGlobals();
  localStorage.clear();
  setCurrentLang("en");
});

describe("language selector", () => {
  it("offers English and Español next to the theme, and starts in English", async () => {
    renderAt("/runs");
    const group = await screen.findByRole("group", { name: en["lang.label"] });
    // Short visible labels, full accessible names.
    expect(within(group).getAllByRole("button").map((b) => b.textContent)).toEqual(["EN", "ES"]);
    expect(within(group).getAllByRole("button").map((b) => b.getAttribute("aria-label"))).toEqual(["English", "Español"]);
    expect(within(group).getByRole("button", { name: "English" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("group", { name: en["theme.label"] })).toBeInTheDocument();
    expect(document.documentElement.lang).toBe("en");
  });

  it("switches the page to Spanish, remembers it and sets <html lang>", async () => {
    renderAt("/runs");
    await userEvent.click(await screen.findByRole("button", { name: "Español" }));
    expect(await screen.findByRole("group", { name: es["lang.label"] })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: es["nav.compare"] })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: en["nav.compare"] })).not.toBeInTheDocument();
    expect(localStorage.getItem("paravit-lang")).toBe("es");
    expect(document.documentElement.lang).toBe("es");
    expect(getLang()).toBe("es");
  });

  it("goes back to English from the same control", async () => {
    renderAt("/runs");
    await userEvent.click(await screen.findByRole("button", { name: "Español" }));
    await userEvent.click(await screen.findByRole("button", { name: "English" }));
    expect(await screen.findByRole("link", { name: en["nav.compare"] })).toBeInTheDocument();
    expect(localStorage.getItem("paravit-lang")).toBe("en");
    expect(document.documentElement.lang).toBe("en");
  });

  it("sends the language to the API and asks again when it changes", async () => {
    renderAt("/runs");
    await screen.findByRole("button", { name: "Español" });
    await waitFor(() => expect(sent.some((c) => c.url === "/api/runs")).toBe(true));
    expect(sent.every((c) => c.lang === "en")).toBe(true);
    const before = sent.length;
    await userEvent.click(screen.getByRole("button", { name: "Español" }));
    await waitFor(() => expect(sent.length).toBeGreaterThan(before));
    expect(sent.slice(before).every((c) => c.lang === "es")).toBe(true);
  });
});

/** Text a person reads in the page: the text nodes and the attributes that carry words. */
function words(root: HTMLElement): string[] {
  const out: string[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) out.push((n.textContent ?? "").trim());
  for (const el of root.querySelectorAll("[aria-label],[title],[placeholder],[alt]")) {
    for (const a of ["aria-label", "title", "placeholder", "alt"]) {
      const v = el.getAttribute(a);
      if (v) out.push(v.trim());
    }
  }
  return out.filter(Boolean);
}

// The English messages that Spanish writes differently: if one is on the page, it was not translated.
// Words that Spanish keeps in English in some other message are left out (they are not a leak), and
// so are the few labels the API sends in English (part 2 of docs/web_idiomas.md: the server answers
// in the language of ``X-Paravit-Lang``).
const KEPT = new Set((Object.keys(en) as (keyof typeof en)[]).filter((k) => en[k] === es[k]).map((k) => en[k] as string));
const FROM_SERVER = new Set(["Model", "Validation loss", "Time per epoch"]);
const ENGLISH = new Set(
  (Object.keys(en) as (keyof typeof en)[])
    .filter((k) => en[k] !== es[k] && en[k].length > 3 && !/\{/.test(en[k]))
    .map((k) => en[k] as string)
    .filter((text) => !KEPT.has(text) && !FROM_SERVER.has(text)),
);

const PAGES: [string, string][] = [
  ["Runs", "/runs"],
  ["Overview", `/runs/${ID}`],
  ["Training", `/runs/${ID}/training`],
  ["Errors", `/runs/${ID}/errors`],
  ["Inside the model", `/runs/${ID}/inside`],
  ["Log", `/runs/${ID}/log`],
  ["Compare", "/compare?runs=r1,r2,r3"],
  ["Predictor", "/predictor"],
  ["Predictor, quality", "/predictor?view=quality"],
  ["Predictor, scaling", "/predictor?view=scaling"],
  ["Predictor, benchmark", "/predictor?view=benchmark"],
  ["Predictor, real runs", "/predictor?view=runs"],
];

describe("every page in Spanish", () => {
  it.each(PAGES)("%s shows no English message, no raw parameter and no key", async (_name, path) => {
    setCurrentLang("es");
    const { container } = renderAt(path);
    await screen.findByRole("link", { name: es["nav.compare"] });
    await waitFor(() => expect(container.textContent).not.toMatch(/Cargando|Calculando|Comparando|Comprobando/), { timeout: 3000 });
    const seen = words(container);
    expect(seen.filter((w) => ENGLISH.has(w))).toEqual([]);
    expect(container.textContent).not.toMatch(/undefined|\{\w+\}|\[object/);
  });
});
