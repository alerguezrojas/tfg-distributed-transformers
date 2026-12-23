import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import type { SweepItem, SweepView } from "../lib/api";
import { checkResponse, estimateView, launchOptions, queueView } from "../test/launchFixtures";

const posts: { path: string; method: string; body: Record<string, unknown> | null }[] = [];

function open(at: string, routes: Record<string, unknown>) {
  posts.length = 0;
  vi.stubGlobal("fetch", vi.fn(async (input: string, init?: RequestInit) => {
    const path = new URL(input, "http://localhost").pathname;
    if (init?.method && init.method !== "GET") posts.push({ path, method: init.method, body: init.body ? JSON.parse(String(init.body)) : null });
    const hit = routes[`${init?.method ?? "GET"} ${path}`] ?? routes[path];
    return hit === undefined ? new Response(JSON.stringify({ detail: "Not found" }), { status: 404 }) : new Response(JSON.stringify(hit));
  }));
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false } });
  render(<ThemeProvider><Providers client={client}><MemoryRouter initialEntries={[at]}><AppRoutes /></MemoryRouter></Providers></ThemeProvider>);
}

beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })));
afterEach(() => vi.unstubAllGlobals());

const CHECK = {
  problem: "", warnings: [], total_s: 7200, can_queue: true,
  items: ["0.0001", "0.0003"].map((value) => ({ value, problems: [], estimate: estimateView({ total_s: 3600 }) })),
};
const LAUNCH = { "/api/launch/options": launchOptions(), "/api/launch/check": checkResponse(), "/api/sweeps/check": CHECK };

async function vary() {
  await userEvent.selectOptions(await screen.findByLabelText("Setting that changes"), "training.lr");
  await userEvent.type(screen.getByLabelText("Values, separated by commas"), "1e-4, 0.0003");
}

it("shows what each value takes and queues them all", async () => {
  open("/launch", { ...LAUNCH, "POST /api/sweeps": { sweep_id: "s", already_queued: false, worker_started: true, first_position: 1 } });
  await vary();
  expect(await screen.findByRole("rowheader", { name: "0.0003" })).toBeInTheDocument();
  expect(screen.getByText(/Together, about/)).toHaveTextContent("2 h");
  expect(screen.queryByRole("button", { name: "Launch" })).toBeNull();
  const add = screen.getByRole("button", { name: "Add the 2 to the queue" });
  await waitFor(() => expect(add).toBeEnabled());
  await userEvent.click(add);
  expect(await screen.findByText(/2 trainings added to the queue/)).toBeInTheDocument();
  expect(add).toBeDisabled();
  const [sent] = posts.filter((p) => p.path === "/api/sweeps");
  expect(sent!.body).toMatchObject({ key: "training.lr", values: ["1e-4", "0.0003"], confirm_warnings: false });
});

it("asks before going on with warnings", async () => {
  open("/launch", { ...LAUNCH, "/api/sweeps/check": { ...CHECK, warnings: ["In use: GPU 0"] }, "POST /api/sweeps": { sweep_id: "s", already_queued: false, worker_started: true, first_position: 1 } });
  await vary();
  const add = await screen.findByRole("button", { name: "Add the 2 to the queue" });
  await waitFor(() => expect(add).toBeEnabled());
  await userEvent.click(add);
  const ask = screen.getByRole("alertdialog");
  expect(ask).toHaveTextContent("In use: GPU 0");
  expect(posts.filter((p) => p.path === "/api/sweeps")).toEqual([]);
  await userEvent.click(within(ask).getByRole("button", { name: "Add to queue anyway" }));
  await waitFor(() => expect(posts.find((p) => p.path === "/api/sweeps")?.body).toMatchObject({ confirm_warnings: true }));
});

it("says what is wrong and does not queue it", async () => {
  open("/launch", { ...LAUNCH, "/api/sweeps/check": { ...CHECK, problem: "Repeated values: 0.0001.", items: [], total_s: null, can_queue: false } });
  await vary();
  expect(await screen.findByText("Repeated values: 0.0001.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Add the 2 to the queue" })).toBeDisabled();
});

const item = (value: string, over: Partial<SweepItem>): SweepItem => ({ value, entry_id: value, state: "waiting", job_id: null, run_id: null, reason: null, metric_name: null, best_val: null, epochs_done: null, duration_s: null, ...over });
const SWEEP: SweepView = {
  id: "s1", key: "training.lr", created: 1, user: "u", strategy: "single", config: "configs/train.yaml", model: "vit_tiny_patch16_224",
  items: [
    item("0.0001", { state: "finished", job_id: "j1", run_id: "r1", metric_name: "AUC", best_val: 0.91, duration_s: 60 }),
    item("0.0003", { state: "finished", job_id: "j2", run_id: "r2", metric_name: "AUC", best_val: 0.93, duration_s: 61 }),
    item("0.001", {}),
  ],
};
const LIVE = { "/api/live": { now: 1, active: [], ended: [], jobs: [], recent_hours: 12, remotes: [] }, "/api/queue": queueView(), "/api/jobs": [], "/api/runs": [], "/api/benchmarks": [], "/api/launch/options": launchOptions() };

it("shows the result of each value, compares its runs and takes out the ones left", async () => {
  open("/live", { ...LIVE, "/api/sweeps": [SWEEP], "DELETE /api/sweeps/s1": [{ ...SWEEP, items: [...SWEEP.items.slice(0, 2), item("0.001", { state: "removed" })] }] });
  const best = (await screen.findByRole("rowheader", { name: "0.0003" })).closest("tr")!;
  expect(best).toHaveTextContent("0.930");
  expect(screen.getByText(/One training per value/)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Compare the 2 runs" })).toHaveAttribute("href", "/compare?runs=r1,r2");
  await userEvent.click(screen.getByRole("button", { name: "Take out the one left" }));
  expect(await screen.findByText("Taken out")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: /Take out the/ })).toBeNull();
});

it("summarises the seeds instead of choosing one", async () => {
  open("/live", { ...LIVE, "/api/sweeps": [{ ...SWEEP, key: "seed" }] });
  expect(await screen.findByText("Mean of 2 seeds: 0.920, standard deviation 0.014.")).toBeInTheDocument();
  expect(screen.queryByText(/One training per value/)).toBeNull();
});
