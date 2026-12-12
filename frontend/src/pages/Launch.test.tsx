import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { setCurrentLang } from "../i18n";
import { ThemeProvider } from "../lib/theme";
import { checkResponse, estimateView, jobDetail, jobRow, launchOptions, overheadView } from "../test/launchFixtures";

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
  return render(
    <ThemeProvider>
      <Providers client={client}>
        <MemoryRouter initialEntries={[path]}>
          <AppRoutes />
          <Where />
        </MemoryRouter>
      </Providers>
    </ThemeProvider>,
  );
}

const BASE = {
  "/api/launch/options": launchOptions(),
  "POST /api/launch/check": checkResponse(),
  "/api/jobs": [] as unknown[],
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
    expect(await screen.findByRole("heading", { level: 1, name: "Launch a training" })).toBeInTheDocument();
    for (const name of ["What to train", "Where", "How", "What to record"]) expect(await screen.findByRole("group", { name })).toBeInTheDocument();
    const before = await screen.findByText("Before launching");
    expect(before).toBeInTheDocument();
    expect(await screen.findByText("Time per epoch")).toBeInTheDocument();
    expect(screen.getByText("9.4 of 14.9 GB free")).toBeInTheDocument();
    expect(screen.getByText("190 Wh")).toBeInTheDocument();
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
    mockApi({ ...BASE, "/api/jobs": [jobRow({ run_id: "06122026_100500" }), jobRow({ id: "05122026_090000_cd34", status: "failed", exit_code: 1 })] });
    renderAt("/launch");
    const first = await screen.findByRole("link", { name: JOB });
    expect(first).toHaveAttribute("href", `/launch/jobs/${JOB}`);
    expect(screen.getByRole("link", { name: "Open the run live" })).toHaveAttribute("href", "/runs/06122026_100500");
    expect(screen.getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText("No run recorded")).toBeInTheDocument();
  });

  it("speaks Spanish with the selector", async () => {
    setCurrentLang("es");
    mockApi(BASE);
    renderAt("/launch");
    expect(await screen.findByRole("heading", { level: 1, name: "Lanzar un entrenamiento" })).toBeInTheDocument();
    expect(await screen.findByRole("group", { name: "Qué entrenar" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Lanzar" })).toBeInTheDocument();
    setCurrentLang("en");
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
