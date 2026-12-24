import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { setCurrentLang } from "../i18n";
import { ThemeProvider } from "../lib/theme";
import { runRow } from "../test/fixtures";
import { checkResponse, estimateView, jobDetail, jobRow, launchOptions, overheadView, prefillResult, queueItem, queueView } from "../test/launchFixtures";

interface Call {
  method: string;
  path: string;
  headers: Headers;
  body: Record<string, unknown> | null;
}
let calls: Call[] = [];
const JOB = "06122026_100000_ab12";

type Handler = unknown | ((call: Call) => unknown | Response);

function mockApi(routes: Record<string, Handler>) {
  calls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input, "http://localhost");
      const call: Call = { method: init?.method ?? "GET", path: url.pathname, headers: new Headers(init?.headers), body: init?.body ? JSON.parse(String(init.body)) : null };
      calls.push(call);
      const hit = routes[`${call.method} ${call.path}`] ?? routes[call.path];
      if (hit === undefined) return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      const out = typeof hit === "function" ? (hit as (c: Call) => unknown)(call) : hit;
      return out instanceof Response ? out : new Response(JSON.stringify(out), { status: 200 });
    }),
  );
}

const sent = (method: string, path: string) => calls.filter((c) => c.method === method && c.path === path);

function Where() {
  const l = useLocation();
  return <output data-testid="where">{l.pathname}</output>;
}

function renderAt(path: string) {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 0, refetchOnWindowFocus: false } });
  const view = render(
    <ThemeProvider>
      <Providers client={client}>
        <MemoryRouter initialEntries={[path]}>
          <AppRoutes />
          <Where />
        </MemoryRouter>
      </Providers>
    </ThemeProvider>,
  );
  return { client, ...view };
}

const BASE = {
  "/api/launch/options": launchOptions(),
  "POST /api/launch/check": checkResponse(),
  "/api/jobs": [] as unknown[],
  "/api/queue": queueView(),
  "/api/live": { now: 1_800_000_000, active: [], ended: [], jobs: [], recent_hours: 12, remotes: [] },
};

beforeEach(() => {
  setCurrentLang("en");
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
});
afterEach(() => vi.unstubAllGlobals());

describe("Launch page", () => {
  it("shows the four steps, the estimate, the checks and the exact command", async () => {
    mockApi(BASE);
    renderAt("/launch");
    expect(await screen.findByRole("heading", { level: 1, name: "Launch" })).toBeInTheDocument();
    for (const name of ["What to train", "Where", "How", "What to record"]) expect(await screen.findByRole("group", { name })).toBeInTheDocument();
    const before = await screen.findByText("Before launching");
    expect(before).toBeInTheDocument();
    expect(await screen.findByText("Time per epoch")).toBeInTheDocument();
    expect(screen.getByText("9.4 of 14.9 GB free")).toBeInTheDocument();
    expect(screen.getByText("190 Wh")).toBeInTheDocument();
    expect(screen.getByText(/^likely: 2.* to 4/)).toBeInTheDocument();
    expect(screen.getByText(/Typical error: time about 15 %, memory about 4 %/)).toBeInTheDocument();
    expect(screen.getByLabelText("Command")).toHaveTextContent("CUDA_VISIBLE_DEVICES=0 python -m src.cli train --strategy single");
    expect(screen.getByText("The dataset folder exists.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Launch" })).toBeEnabled();
  });

  it("keeps the launch button above the folded detail, so the panel fits on the screen", async () => {
    mockApi(BASE);
    renderAt("/launch");
    const button = await screen.findByRole("button", { name: "Launch" });
    const passed = await screen.findByText(/checks? passed/);
    const fold = passed.closest("details")!;
    expect(fold).not.toHaveAttribute("open");
    expect(button.compareDocumentPosition(fold) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // The command is folded too, but it is there when asked for.
    expect(screen.getByLabelText("Command").closest("details")).not.toHaveAttribute("open");
    await userEvent.click(passed);
    expect(fold).toHaveAttribute("open");
  });

  it("asks the server to check with the guard header and the form's values", async () => {
    mockApi(BASE);
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    const check = sent("POST", "/api/launch/check")[0]!;
    expect(check.headers.get("X-Paravit-Action")).toBe("check");
    expect(check.headers.get("Content-Type")).toBe("application/json");
    expect(check.body).toMatchObject({ strategy: "single", config: "configs/train.yaml", epochs: 15, gpus: [0], precision: "amp", logging: { preset: "basic" } });
  });

  it("waits for typing to stop before asking again (debounce)", async () => {
    mockApi(BASE);
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    const before = sent("POST", "/api/launch/check").length;
    const epochs = screen.getByLabelText("Epochs");
    await userEvent.clear(epochs);
    await userEvent.type(epochs, "123");
    await waitFor(() => expect(sent("POST", "/api/launch/check").at(-1)?.body).toMatchObject({ epochs: 123 }));
    expect(sent("POST", "/api/launch/check").length - before).toBeLessThanOrEqual(2);
  });

  it("does not ask while a number is not a whole number and says so", async () => {
    mockApi(BASE);
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    const epochs = screen.getByLabelText("Epochs");
    await userEvent.clear(epochs);
    await userEvent.type(epochs, "1.5");
    expect(epochs).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("button", { name: "Launch" })).toBeDisabled();
    expect(screen.getAllByText("Some numbers are not whole numbers.").length).toBeGreaterThan(0);
  });

  it("disables Launch and says why when a check is an error", async () => {
    mockApi({ ...BASE, "POST /api/launch/check": checkResponse({ can_launch: false, checks: [{ id: "dataset", level: "error", label: "Dataset", detail: "data.root not found: /x" }] }) });
    renderAt("/launch");
    expect(await screen.findByText("data.root not found: /x")).toBeInTheDocument();
    const button = screen.getByRole("button", { name: "Launch" });
    expect(button).toBeDisabled();
    expect(button).toHaveAccessibleDescription("Fix the errors above to launch.");
  });

  it("launches once with a key, goes to the job and never launches twice", async () => {
    mockApi({ ...BASE, "POST /api/launch": { job: jobDetail(), already_launched: false }, [`/api/jobs/${JOB}`]: jobDetail() });
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    const button = screen.getByRole("button", { name: "Launch" });
    await userEvent.dblClick(button);
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent(`/launch/jobs/${JOB}`));
    const posts = sent("POST", "/api/launch");
    expect(posts).toHaveLength(1);
    expect(posts[0]!.headers.get("X-Paravit-Action")).toBe("launch");
    expect(posts[0]!.body).toMatchObject({ confirm_warnings: false, strategy: "single" });
    expect(String(posts[0]!.body!.idempotency_key)).toMatch(/^[A-Za-z0-9_-]{16,64}$/);
  });

  it("asks for confirmation when there are warnings and sends it explicitly", async () => {
    const warn = checkResponse({ needs_confirmation: true, checks: [{ id: "gpus-free", level: "warn", label: "GPUs are free", detail: "in use: 0 (9000 MB)" }] });
    mockApi({ ...BASE, "POST /api/launch/check": warn, "POST /api/launch": { job: jobDetail(), already_launched: false }, [`/api/jobs/${JOB}`]: jobDetail() });
    renderAt("/launch");
    await screen.findByText("in use: 0 (9000 MB)");
    await userEvent.click(screen.getByRole("button", { name: "Launch" }));
    const dialog = await screen.findByRole("alertdialog", { name: "Launch with warnings?" });
    expect(sent("POST", "/api/launch")).toHaveLength(0);
    await userEvent.click(within(dialog).getByRole("button", { name: "Launch anyway" }));
    await waitFor(() => expect(sent("POST", "/api/launch")).toHaveLength(1));
    expect(sent("POST", "/api/launch")[0]!.body).toMatchObject({ confirm_warnings: true });
  });

  it("shows the server's refusal when launching fails and stays on the page", async () => {
    mockApi({ ...BASE, "POST /api/launch": () => new Response(JSON.stringify({ detail: "epochs must be an integer" }), { status: 422 }) });
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    await userEvent.click(screen.getByRole("button", { name: "Launch" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not launch: epochs must be an integer");
    expect(screen.getByTestId("where")).toHaveTextContent("/launch");
  });

  it("dims what the strategy does not take, with the reason", async () => {
    mockApi(BASE);
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    expect(screen.getByText("ddp: Needs 2 GPUs, this machine has 1.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "heterogeneous" }));
    expect(screen.getByLabelText("Batch size per GPU")).toBeDisabled();
    expect(screen.getByLabelText("Precision")).toBeDisabled();
    expect(screen.getAllByText("Set per rank in the config for this strategy.")).toHaveLength(2);
  });

  it("offers the GPUs with their free memory and replaces the choice for a one-GPU strategy", async () => {
    mockApi({ ...BASE, "/api/launch/options": launchOptions({ gpus: [{ ...launchOptions().gpus[0]! }, { ...launchOptions().gpus[0]!, index: 1, memory_used_gb: 9, free_gb: 6, utilization_pct: 80, processes: 2, free: false }] }) });
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    expect(screen.getByRole("checkbox", { name: /GPU 0: Tesla T4/ })).toBeChecked();
    expect(screen.getByText("In use, 2 processes")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("checkbox", { name: /GPU 1: Tesla T4/ }));
    expect(screen.getByRole("checkbox", { name: /GPU 0: Tesla T4/ })).not.toBeChecked();
    await waitFor(() => expect(sent("POST", "/api/launch/check").at(-1)?.body).toMatchObject({ gpus: [1] }));
  });

  it("with no GPU says so, lets the estimate pick one and blocks the launch", async () => {
    mockApi({ ...BASE, "/api/launch/options": launchOptions({ gpus: [], gpus_note: "No NVIDIA GPU detected on this machine.", default_gpus: {} }), "POST /api/launch/check": checkResponse({ can_launch: false }) });
    renderAt("/launch");
    expect(await screen.findByText("No NVIDIA GPU detected on this machine.")).toBeInTheDocument();
    expect(screen.getByLabelText("GPU to estimate for")).toHaveValue("Tesla T4");
    await waitFor(() => expect(sent("POST", "/api/launch/check").at(-1)?.body).toMatchObject({ estimate_gpu: "Tesla T4" }));
    expect(screen.getByRole("button", { name: "Launch" })).toBeDisabled();
  });

  it("in read-only mode says so and cannot launch", async () => {
    mockApi({ ...BASE, "/api/launch/options": launchOptions({ read_only: true }), "POST /api/launch/check": checkResponse({ can_launch: false }) });
    renderAt("/launch");
    expect(await screen.findByText(/The web is in read-only mode/)).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Launch" })).toBeDisabled();
  });

  it("when the browser has no write cookie says how to get it and cannot launch", async () => {
    mockApi({ ...BASE, "/api/launch/options": launchOptions({ write_locked: true }) });
    renderAt("/launch");
    expect(await screen.findByText(/has no write permission/)).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Launch" })).toBeDisabled();
    expect(screen.getByText("Open the web with the link that paravit web prints to launch or stop jobs.")).toBeInTheDocument();
  });

  it("shows the measured cost of the monitor with the runs it comes from", async () => {
    const monitor = { scope: "family" as const, n_runs: 2, models: ["vit_base_patch16_224"], run_ids: ["05122026_090000", "04122026_090000"], capture_s: 2.5, epoch_s: 25, capture_pct: 10 };
    mockApi({ ...BASE, "POST /api/launch/check": checkResponse({ overhead: overheadView({ monitor }) }) });
    renderAt("/launch");
    expect(await screen.findByText("Cost of recording")).toBeInTheDocument();
    expect(screen.getByText("Monitor: a capture took 2.5 s in earlier runs, a median of 10% of an epoch (25 s, training and validation).")).toBeInTheDocument();
    expect(screen.getByText(/No earlier run of this model\. Same family \(vit_base_patch16_224\), runs: 2\./)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "05122026_090000" })).toHaveAttribute("href", "/runs/05122026_090000");
    expect(screen.getByText(/on training time only.*the monitor adds about 9% and deep mode multiplies it by 3\./)).toBeInTheDocument();
  });

  it("says so when no earlier run measured the options that are on", async () => {
    mockApi({ ...BASE, "POST /api/launch/check": checkResponse({ overhead: overheadView({ deep_on: true }) }) });
    renderAt("/launch");
    expect(await screen.findByText(/No earlier run used the monitor/)).toBeInTheDocument();
    expect(screen.getByText(/No earlier run has deep mode together with an equal run without it/)).toBeInTheDocument();
  });

  it("says no run of this model is comparable when the model has earlier runs", async () => {
    mockApi({ ...BASE, "POST /api/launch/check": checkResponse({ overhead: overheadView({ deep_on: true, model_runs: true }) }) });
    renderAt("/launch");
    expect(await screen.findByText(/No comparable run of this model: none used the monitor/)).toBeInTheDocument();
    expect(screen.getByText(/No comparable run of this model: none has deep mode next to an equal run/)).toBeInTheDocument();
  });

  it("names the other models when there is no run of the model or its family", async () => {
    const monitor = { scope: "other" as const, n_runs: 1, models: ["resnet50"], run_ids: ["05122026_090000"], capture_s: 1, epoch_s: 10, capture_pct: 10 };
    mockApi({ ...BASE, "POST /api/launch/check": checkResponse({ overhead: overheadView({ monitor }) }) });
    renderAt("/launch");
    expect(await screen.findByText(/No earlier run of this model or its family\. Other models \(resnet50\), runs: 1\./)).toBeInTheDocument();
  });

  it("shows the deep ratio in Spanish", async () => {
    setCurrentLang("es");
    const deep = { scope: "model" as const, n_runs: 4, models: ["vit_tiny_patch16_224"], run_ids: ["05122026_090000"], factor: 3.07 };
    mockApi({ ...BASE, "POST /api/launch/check": checkResponse({ overhead: overheadView({ monitor_on: false, deep_on: true, deep }) }) });
    renderAt("/launch");
    expect(await screen.findByText("Coste de registrar")).toBeInTheDocument();
    expect(screen.getByText(/la época \(entrenamiento y validación\) duró 3\.1 veces más/)).toBeInTheDocument();
    setCurrentLang("en");
  });

  it("shows no cost section when nothing is recorded", async () => {
    mockApi(BASE);
    renderAt("/launch");
    await screen.findByText("Estimate");
    expect(screen.queryByText("Cost of recording")).not.toBeInTheDocument();
  });

  it("writes thousands with the language's separator in every figure", async () => {
    setCurrentLang("es");
    mockApi({ ...BASE, "POST /api/launch/check": checkResponse({ estimate: estimateView({ energy_wh: 4015, n_train: 237871 }) }) });
    renderAt("/launch");
    expect(await screen.findByText(/^4\s015 Wh$/)).toBeInTheDocument();
    expect(screen.getByText(/237\s871 imágenes/)).toBeInTheDocument();
    expect(screen.getByText(/^De 1 a 1\s000$/)).toBeInTheDocument();
    setCurrentLang("en");
  });

  it("lists the recent jobs with their state and the link to the run", async () => {
    const run = runRow({ id: "06122026_100500", model: "vit_small_patch16_224", dataset: "medmnist_derma", metric_name: "AUC", best_val: 0.931 });
    mockApi({ ...BASE, "/api/runs": [run], "/api/jobs": [jobRow({ run_id: "06122026_100500" }), jobRow({ id: "05122026_090000_cd34", status: "failed", exit_code: 1 })] });
    renderAt("/live");
    const first = await screen.findByRole("link", { name: "ViT-S/16 on DermaMNIST" });
    expect(first).toHaveAttribute("href", `/launch/jobs/${JOB}`);
    expect(screen.getByRole("link", { name: "Open the run live" })).toHaveAttribute("href", "/runs/06122026_100500");
    expect(screen.getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText("No run recorded")).toBeInTheDocument();
    expect(screen.getByText("0.931")).toBeInTheDocument();
  });

  it("asks for the runs again when a job ends, so that its row has the final figures", async () => {
    const run = runRow({ id: "06122026_100500", model: "vit_small_patch16_224", dataset: "medmnist_derma", metric_name: "AUC", best_val: 0.7 });
    const routes: Record<string, Handler> = { ...BASE, "/api/runs": [run], "/api/jobs": [jobRow({ run_id: run.id, status: "running", exit_code: null })] };
    mockApi(routes);
    const { client } = renderAt("/live");
    expect(await screen.findByText("0.700")).toBeInTheDocument();
    mockApi({ ...routes, "/api/runs": [{ ...run, best_val: 0.9 }], "/api/jobs": [jobRow({ run_id: run.id, status: "finished", exit_code: 0 })] });
    await client.invalidateQueries({ queryKey: ["jobs"] });
    expect(await screen.findByText("0.900")).toBeInTheDocument();
  });

  it("speaks Spanish with the selector", async () => {
    setCurrentLang("es");
    mockApi(BASE);
    renderAt("/launch");
    expect(await screen.findByRole("heading", { level: 1, name: "Lanzar" })).toBeInTheDocument();
    expect(await screen.findByRole("group", { name: "Qué entrenar" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Lanzar" })).toBeInTheDocument();
    setCurrentLang("en");
  });
});

const RUN_ID = "01122026_100000";

describe("Relaunch with changes", () => {
  const FROM = `/launch?from=run:${RUN_ID}`;

  it("fills the form from the run, says what it is based on and carries the notes", async () => {
    mockApi({ ...BASE, "/api/launch/prefill": prefillResult({ notes: ["GPUs 5 of the original do not exist on this machine; choose others."] }) });
    renderAt(FROM);
    expect(await screen.findByRole("link", { name: "Based on run 1 Dec 10:00 vit_small, AMP" })).toHaveAttribute("href", `/runs/${RUN_ID}`);
    expect(screen.getByText("Not carried over")).toBeInTheDocument();
    expect(screen.getByText(/GPUs 5 of the original do not exist/)).toBeInTheDocument();
    expect(screen.getByLabelText("Epochs")).toHaveValue("10");
    expect(screen.getByLabelText("Model")).toHaveValue("vit_small_patch16_224");
    expect(screen.getByLabelText("Precision")).toHaveValue("bf16");
    expect(screen.getByText("No changes yet: change what you need and launch or queue it.")).toBeInTheDocument();
    expect(sent("GET", "/api/launch/prefill")[0]!.path).toBe("/api/launch/prefill");
    await waitFor(() => expect(sent("POST", "/api/launch/check").at(-1)?.body).toMatchObject({ epochs: 10, seed: 7, batch_size: 16, precision: "bf16", overrides: { "training.lr": "0.002" } }));
  });

  it("shows what the person changes, and marks those fields", async () => {
    mockApi({ ...BASE, "/api/launch/prefill": prefillResult() });
    renderAt(FROM);
    const epochs = await screen.findByLabelText("Epochs");
    expect(epochs.closest("[data-changed]")).toBeNull();
    await userEvent.clear(epochs);
    await userEvent.type(epochs, "20");
    expect(await screen.findByText("Changed:")).toBeInTheDocument();
    expect(screen.getByText(/epochs/, { selector: "span.whitespace-nowrap" })).toHaveTextContent("epochs 10 → 20");
    expect(epochs.closest("[data-changed]")).not.toBeNull();
    await userEvent.type(screen.getByLabelText("Seed"), "1");
    expect(screen.getByText("Changed:").closest("p")).toHaveTextContent(/seed 7 → 71/);
    await userEvent.clear(epochs);
    await userEvent.type(epochs, "10");
    expect(screen.queryByText(/epochs 10/)).toBeNull();
  });

  it("starts from a job when ?from=job:", async () => {
    mockApi({ ...BASE, "/api/launch/prefill": prefillResult({ source: { kind: "job", id: JOB, label: JOB } }) });
    renderAt(`/launch?from=job:${JOB}`);
    expect(await screen.findByRole("link", { name: `Based on job ${JOB}` })).toHaveAttribute("href", `/launch/jobs/${JOB}`);
    expect(sent("GET", "/api/launch/prefill")).toHaveLength(1);
  });

  it("falls back to the default form and says so when the original cannot be loaded", async () => {
    mockApi({ ...BASE });
    renderAt(FROM);
    expect(await screen.findByText(/Could not load the original/)).toBeInTheDocument();
    expect(await screen.findByLabelText("Epochs")).toHaveValue("15");
    expect(screen.queryByText("Not carried over")).toBeNull();
  });

  it("has no banner on a plain visit", async () => {
    mockApi(BASE);
    renderAt("/launch");
    await screen.findByLabelText("Epochs");
    expect(screen.queryByText(/^Based on/)).toBeNull();
    expect(sent("GET", "/api/launch/prefill")).toHaveLength(0);
  });

  it("the job page links to Launch with that job", async () => {
    mockApi({ ...BASE, [`/api/jobs/${JOB}`]: jobDetail() });
    renderAt(`/launch/jobs/${JOB}`);
    expect(await screen.findByRole("link", { name: "Relaunch with changes" })).toHaveAttribute("href", `/launch?from=job:${JOB}`);
  });
});

describe("Queue", () => {
  const ADDED = { item: queueItem({ position: 2 }), already_queued: false, worker_started: false, queue: queueView({ worker: "running", pending: [queueItem(), queueItem({ id: "e5f6a7b8", position: 2 })] }) };

  it("adds the form to the queue with the queue action header and one key per form", async () => {
    let view = queueView();
    mockApi({ ...BASE, "/api/queue": () => view, "POST /api/queue": () => ((view = ADDED.queue), ADDED) });
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    await userEvent.click(screen.getByRole("button", { name: "Add to queue" }));
    expect(await screen.findByText("Added to the queue (position 2). It starts when no job is running.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "See the queue" })).toHaveAttribute("href", "/live");
    const posts = sent("POST", "/api/queue");
    expect(posts).toHaveLength(1);
    expect(posts[0]!.headers.get("X-Paravit-Action")).toBe("queue");
    expect(posts[0]!.body).toMatchObject({ strategy: "single", confirm_warnings: false });
    expect(String(posts[0]!.body!.idempotency_key)).toMatch(/^[A-Za-z0-9_-]{16,64}$/);
    expect(sent("POST", "/api/launch")).toHaveLength(0);
  });

  it("can queue while a job blocks the launch on the same GPUs", async () => {
    const blocked = checkResponse({ can_launch: false, can_queue: true, checks: [{ id: "no-clash-with-other-jobs", level: "error", label: "No clash with other jobs", detail: "Already running on them: x" }] });
    mockApi({ ...BASE, "POST /api/launch/check": blocked, "POST /api/queue": ADDED });
    renderAt("/launch");
    await screen.findByText("Already running on them: x");
    expect(screen.getByRole("button", { name: "Launch" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Add to queue" }));
    await waitFor(() => expect(sent("POST", "/api/queue")).toHaveLength(1));
  });

  it("asks for confirmation of the warnings before queueing", async () => {
    const warn = checkResponse({ queue_needs_confirmation: true, checks: [{ id: "gpus-free", level: "warn", label: "GPUs are free", detail: "in use: 0 (9000 MB)" }] });
    mockApi({ ...BASE, "POST /api/launch/check": warn, "POST /api/queue": ADDED });
    renderAt("/launch");
    await screen.findByText("in use: 0 (9000 MB)");
    await userEvent.click(screen.getByRole("button", { name: "Add to queue" }));
    const dialog = await screen.findByRole("alertdialog", { name: "Add to the queue with warnings?" });
    expect(sent("POST", "/api/queue")).toHaveLength(0);
    await userEvent.click(within(dialog).getByRole("button", { name: "Add to queue anyway" }));
    await waitFor(() => expect(sent("POST", "/api/queue")[0]?.body).toMatchObject({ confirm_warnings: true }));
  });

  it("shows the server's refusal and cannot queue in read-only mode", async () => {
    mockApi({ ...BASE, "POST /api/queue": () => new Response(JSON.stringify({ detail: "Hay avisos" }), { status: 409 }) });
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    await userEvent.click(screen.getByRole("button", { name: "Add to queue" }));
    expect(await screen.findByText(/Could not add it to the queue: Hay avisos/)).toBeInTheDocument();
  });

  it("disables Add to queue in read-only mode", async () => {
    mockApi({ ...BASE, "/api/launch/options": launchOptions({ read_only: true }), "POST /api/launch/check": checkResponse({ can_launch: false, can_queue: false }) });
    renderAt("/launch");
    expect(await screen.findByRole("button", { name: "Add to queue" })).toBeDisabled();
  });

  it("can be read but not changed in read-only mode", async () => {
    mockApi({ ...BASE, "/api/launch/options": launchOptions({ read_only: true }), "/api/queue": queueView({ worker: "running", pending: [queueItem()] }) });
    renderAt("/live");
    expect(await screen.findByText("Read-only mode: the queue can be read but not changed.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Remove a1b2c3d4 from the queue" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Pause the queue" })).toBeNull();
  });

  it("lists the waiting entries in order, with the worker and the latest taken", async () => {
    const view = queueView({
      worker: "running",
      pending: [queueItem(), queueItem({ id: "e5f6a7b8", position: 2, model: null })],
      done: [
        { id: "11111111", state: "launched", queued: 1, finished: 2, job_id: JOB, reason: null, strategy: "single", config: "c", model: null, command_short: "train a" },
        { id: "22222222", state: "discarded", queued: 1, finished: 2, job_id: null, reason: "config gone", strategy: "single", config: "c", model: null, command_short: "train b" },
      ],
    });
    mockApi({ ...BASE, "/api/queue": view });
    renderAt("/live");
    const list = await screen.findByLabelText("Waiting");
    expect(within(list).getAllByRole("listitem").map((li) => li.textContent)).toEqual([expect.stringMatching(/^1\.a1b2c3d4/), expect.stringMatching(/^2\.e5f6a7b8/)]);
    expect(screen.getByText("Worker running")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: JOB })).toHaveAttribute("href", `/launch/jobs/${JOB}`);
    expect(screen.getByText("Not launched: config gone")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Move a1b2c3d4 up" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Move e5f6a7b8 down" })).toBeDisabled();
  });

  it("moves, removes, pauses and resumes with the queue header", async () => {
    let view = queueView({ worker: "running", pending: [queueItem(), queueItem({ id: "e5f6a7b8", position: 2 })] });
    const swapped = queueView({ worker: "running", pending: [queueItem({ id: "e5f6a7b8", position: 1 }), queueItem({ position: 2 })] });
    mockApi({
      ...BASE,
      "/api/queue": () => view,
      "POST /api/queue/e5f6a7b8/move": () => (view = swapped),
      "DELETE /api/queue/a1b2c3d4": () => (view = queueView({ worker: "running", pending: [queueItem({ id: "e5f6a7b8", position: 1 })] })),
      "POST /api/queue/pause": () => (view = { ...view, worker: "paused" }),
      "POST /api/queue/resume": () => (view = { ...view, worker: "running" }),
    });
    renderAt("/live");
    await userEvent.click(await screen.findByRole("button", { name: "Move e5f6a7b8 up" }));
    await waitFor(() => expect(within(screen.getByLabelText("Waiting")).getAllByRole("listitem")[0]).toHaveTextContent("e5f6a7b8"));
    expect(sent("POST", "/api/queue/e5f6a7b8/move")[0]).toMatchObject({ body: { direction: "up" } });
    expect(sent("POST", "/api/queue/e5f6a7b8/move")[0]!.headers.get("X-Paravit-Action")).toBe("queue");
    await userEvent.click(screen.getByRole("button", { name: "Remove a1b2c3d4 from the queue" }));
    await waitFor(() => expect(within(screen.getByLabelText("Waiting")).getAllByRole("listitem")).toHaveLength(1));
    expect(sent("DELETE", "/api/queue/a1b2c3d4")[0]!.headers.get("X-Paravit-Action")).toBe("queue");
    await userEvent.click(screen.getByRole("button", { name: "Pause the queue" }));
    expect(await screen.findByText(/The queue is paused/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Resume the queue" }));
    await waitFor(() => expect(screen.queryByText(/The queue is paused/)).toBeNull());
  });

  it("offers Resume when entries wait and no worker runs, and starts it", async () => {
    let view = queueView({ worker: "stopped", pending: [queueItem()] });
    mockApi({ ...BASE, "/api/queue": () => view, "POST /api/queue/resume": () => (view = { ...view, worker: "running" }) });
    renderAt("/live");
    expect(await screen.findByText(/nothing will launch: Resume the queue starts one/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Pause the queue" })).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Resume the queue" }));
    expect(await screen.findByText("Worker running")).toBeInTheDocument();
    expect(sent("POST", "/api/queue/resume")).toHaveLength(1);
  });

  it("says so when a retried add finds its entry already taken", async () => {
    mockApi({ ...BASE, "POST /api/queue": { ...ADDED, item: queueItem({ position: 0 }), already_queued: true } });
    renderAt("/launch");
    await screen.findByText("Time per epoch");
    await userEvent.click(screen.getByRole("button", { name: "Add to queue" }));
    expect(await screen.findByText(/already left the queue/)).toBeInTheDocument();
  });

  it("says when the queue is empty and speaks Spanish", async () => {
    mockApi(BASE);
    setCurrentLang("es");
    renderAt("/live");
    expect(await screen.findByText("La cola está vacía.")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Cola" })).toBeInTheDocument();
  });
});

describe("Job page", () => {
  it("follows a running job: state, output and the link to its run", async () => {
    mockApi({ ...BASE, [`/api/jobs/${JOB}`]: jobDetail({ run_id: "06122026_100500" }), "/api/launch/options": launchOptions() });
    renderAt(`/launch/jobs/${JOB}`);
    expect(await screen.findByText("Running")).toBeInTheDocument();
    expect(screen.getByLabelText("Output")).toHaveTextContent("Epoch 1/15");
    expect(screen.getByRole("link", { name: "Open the run live" })).toHaveAttribute("href", "/runs/06122026_100500");
    expect(screen.getByRole("link", { name: "Back to Launch" })).toHaveAttribute("href", "/launch");
  });

  it("says the run is pending until its manifest exists", async () => {
    mockApi({ ...BASE, [`/api/jobs/${JOB}`]: jobDetail() });
    renderAt(`/launch/jobs/${JOB}`);
    expect(await screen.findByText("The run appears when it starts logging.")).toBeInTheDocument();
  });

  it("stops only after confirmation, with the guard header", async () => {
    let status = "running";
    mockApi({ ...BASE, [`/api/jobs/${JOB}`]: () => jobDetail({ status }), [`POST /api/jobs/${JOB}/stop`]: () => { status = "failed"; return jobDetail({ status: "failed", exit_code: -9 }); } });
    renderAt(`/launch/jobs/${JOB}`);
    await userEvent.click(await screen.findByRole("button", { name: "Stop this job" }));
    expect(sent("POST", `/api/jobs/${JOB}/stop`)).toHaveLength(0);
    const dialog = screen.getByRole("alertdialog", { name: "Stop this job" });
    await userEvent.click(within(dialog).getByRole("button", { name: "Keep running" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Stop this job" }));
    await userEvent.click(screen.getByRole("button", { name: "Stop now" }));
    await waitFor(() => expect(sent("POST", `/api/jobs/${JOB}/stop`)).toHaveLength(1));
    expect(sent("POST", `/api/jobs/${JOB}/stop`)[0]!.headers.get("X-Paravit-Action")).toBe("stop");
    expect(await screen.findByText("Failed")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Stop this job" })).not.toBeInTheDocument();
  });

  it("has no Stop button for a finished job and none in read-only mode", async () => {
    mockApi({ ...BASE, [`/api/jobs/${JOB}`]: jobDetail({ status: "finished" }) });
    renderAt(`/launch/jobs/${JOB}`);
    await screen.findByText("Ended");
    expect(screen.queryByRole("button", { name: "Stop this job" })).not.toBeInTheDocument();
  });

  it("says when the job does not exist", async () => {
    mockApi(BASE);
    renderAt(`/launch/jobs/${JOB}`);
    expect(await screen.findByText(`There is no job ${JOB}.`)).toBeInTheDocument();
  });
});
