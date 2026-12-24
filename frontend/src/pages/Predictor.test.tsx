import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import type { BenchmarkJob } from "../lib/api";
import { runDetail, runRow } from "../test/fixtures";
import { launchOptions } from "../test/launchFixtures";
import { benchmark, estimate, options, prediction, quality, recommendation, runPredictions, scaling } from "../test/predictorFixtures";

// ECharts needs a canvas, which jsdom does not have: the options are checked in predictorCharts.test.ts.
vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ROWS = [runRow({ id: "r1", model: "vit_base_patch16_224", mode: "ddp", precision: "fp32", dataset: "bigearthnet", started_at: "2026-11-02T10:00:00" })];
let urls: string[] = [];
const ID = "01122026_100000";

function mockApi(routes: Record<string, unknown | ((url: URL) => unknown)>) {
  urls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (...[input]: [string, RequestInit?]) => {
      urls.push(input);
      const url = new URL(input, "http://localhost");
      const hit = routes[url.pathname];
      if (hit === undefined) return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      return new Response(JSON.stringify(typeof hit === "function" ? hit(url) : hit), { status: 200 });
    }),
  );
}

function Where() {
  const l = useLocation();
  return <output data-testid="where">{`${l.pathname}${l.search}`}</output>;
}

function renderAt(path: string) {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 10_000, refetchOnWindowFocus: false } });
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

const API = {
  "/api/runs": ROWS,
  "/api/predictor/options": options(),
  "/api/predictor/estimate": estimate(),
  "/api/predictor/quality": quality(),
  "/api/predictor/scaling": scaling(),
  "/api/predictor/benchmarks": [{ id: "benchmark_04062026_173251", label: "vit_base on Tesla T4, 04/06/2026 17:32", env: "kaggle", model: "vit_base_patch16_224", gpu: "Tesla T4" }],
  "/api/predictor/benchmarks/benchmark_04062026_173251": benchmark(),
  "/api/predictor/runs": runPredictions([prediction("r1")]),
};

beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })));
afterEach(() => vi.unstubAllGlobals());

describe("Predictor page", () => {
  it("shows where the time will probably fall, and how often it did", async () => {
    const view = estimate({ range: { epoch_low_s: 96, epoch_high_s: 168, total_low_s: 1440, total_high_s: 2520, setups: 70, coverage: 0.8, new_dataset_coverage: 0.64 } });
    mockApi({ ...API, "/api/predictor/estimate": view });
    renderAt("/predictor");
    expect(await screen.findByText("Likely range: 1.6 min to 2.8 min per epoch, 24.0 min to 42.0 min in total.")).toBeInTheDocument();
    expect(screen.getByText(/It comes from 70 similar setups .* in 8 of every 10 .* with a new dataset, in 64 %/)).toBeInTheDocument();
  });

  it("puts next to the figures why a run will take clearly longer, instead of the range", async () => {
    mockApi({ ...API, "/api/predictor/estimate": estimate({ warning: "ConvNeXt in fp32 trained slower." }) });
    renderAt("/predictor");
    expect(await screen.findByText("ConvNeXt in fp32 trained slower.")).toBeInTheDocument();
    expect(screen.queryByText(/^No likely range/)).toBeNull();
  });

  it("opens with the sentence and the four figures of the default configuration", async () => {
    mockApi(API);
    renderAt("/predictor");
    expect(await screen.findByText(/ViT-B\/16 on 2 x Tesla T4, ddp: an epoch takes 2\.0 min, 15 epochs 30\.0 min/)).toBeInTheDocument();
    const strip = screen.getByLabelText("Prediction for this configuration");
    expect(within(strip).getByText("Epoch time").nextSibling).toHaveTextContent("2.0 min");
    expect(within(strip).getByText("training 1.7 min, validation 20 s")).toBeInTheDocument();
    expect(within(strip).getByText("fits in 16 GB")).toBeInTheDocument();
    expect(screen.getByText(/On Tesla T4 the predicted epoch time has been off by a median of 16 % over 50 real runs/)).toBeInTheDocument();
    expect(screen.getByText(/^No likely range/)).toBeInTheDocument();                          // fp32
    // The browser asks the API: the form's values travel as query parameters.
    const call = urls.find((u) => u.startsWith("/api/predictor/estimate"))!;
    expect(new URL(call, "http://x").searchParams.get("gpu")).toBe("Tesla T4");
  });

  it("links to the real runs that have this configuration", async () => {
    mockApi(API);
    renderAt("/predictor");
    const link = await screen.findByRole("link", { name: /ViT-B\/16 on BigEarthNet, ddp, fp32/ });
    expect(link).toHaveAttribute("href", "/runs/r1");
    expect(screen.getByText(/A real run has this configuration/)).toBeInTheDocument();
  });

  it("changes the answer and the address when the form changes", async () => {
    mockApi({ ...API, "/api/predictor/estimate": (u: URL) => estimate({ epoch_s: u.searchParams.get("gpu") === "H100" ? 30 : 119.97 }) });
    renderAt("/predictor");
    await screen.findByText(/an epoch takes 2\.0 min/);
    await userEvent.selectOptions(screen.getByLabelText("GPU"), "H100");
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent("gpu=H100"));
    await screen.findByText(/an epoch takes 30 s/);
  });

  it("keeps the view and the configuration in the address", async () => {
    mockApi(API);
    renderAt("/predictor?gpu=H100&view=scaling&precision=amp");
    await screen.findByText(/an epoch takes/);
    // An old link to a view that is now a part of the estimate.
    expect(screen.getByRole("button", { name: "Estimate", pressed: true })).toBeInTheDocument();
    expect(await screen.findByText(/Speedup against one GPU/)).toBeInTheDocument();
    const call = urls.find((u) => u.startsWith("/api/predictor/estimate"))!;
    expect(new URL(call, "http://x").searchParams.get("precision")).toBe("amp");
    await userEvent.click(screen.getByRole("button", { name: "How accurate it is" }));
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent("view=accuracy"));
    expect(screen.getByTestId("where")).toHaveTextContent("gpu=H100");
  });

  it("chooses the settings for the hours there are and hands them to the estimate", async () => {
    mockApi({ ...API, "/api/predictor/recommend": (u: URL) => recommendation({ hours: Number(u.searchParams.get("hours")) }) });
    renderAt("/predictor?view=settings");
    expect(await screen.findByText("For ViT-B/16 on 2 x Tesla T4: ddp, amp and batch 32 per GPU (64 in total).")).toBeInTheDocument();
    // What the recommendation answers is not asked for.
    for (const label of ["Strategy", "Precision", "Epochs"]) expect(screen.queryByLabelText(label)).toBeNull();
    const table = screen.getByRole("table", { name: "Batches compared" });
    expect(within(table).getByRole("row", { current: true })).toHaveTextContent(/^32recommended6460 s240/);
    expect(screen.getByText("207 if it runs slower, by the usual error")).toBeInTheDocument();
    const hours = screen.getByLabelText("Hours available");
    await userEvent.clear(hours);
    await userEvent.type(hours, "4");
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent("hours=4"));
    expect((await screen.findAllByText("Epochs in 4 h")).length).toBeGreaterThan(0);
    await userEvent.click(screen.getByRole("button", { name: "See the estimate with these settings" }));
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent(/precision=amp.*batch=64&epochs=240/));
    expect(screen.getByTestId("where")).not.toHaveTextContent("view=");
  });

  it("with one GPU asks for one, and with two again for both", async () => {
    mockApi({ ...API, "/api/predictor/recommend": recommendation() });
    renderAt("/predictor?view=settings&strategy=single&n_gpus=1");
    const gpus = await screen.findByLabelText("Number of GPUs");
    expect(gpus).toHaveValue(1);
    await userEvent.clear(gpus);
    await userEvent.type(gpus, "2");
    await waitFor(() => expect(urls.some((u) => u.startsWith("/api/predictor/recommend") && u.includes("n_gpus=2"))).toBe(true));
    expect(gpus).toHaveValue(2);
  });

  it("says when the network does not fit in any way", async () => {
    mockApi({ ...API, "/api/predictor/recommend": recommendation({ params: null, options: [] }) });
    renderAt("/predictor?view=settings");
    expect(await screen.findByText("ViT-B/16 does not fit in 16 GB GPUs, neither with batch 1 nor split in two.")).toBeInTheDocument();
  });

  it("shows the formulas and the F1 to expect under the answer, and the record of the predictor apart", async () => {
    mockApi(API);
    renderAt("/predictor");
    expect(await screen.findByRole("heading", { name: "Time per epoch" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Memory per GPU" })).toBeInTheDocument();
    expect(await screen.findByText("0.549")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "How accurate it is" }));
    expect(screen.queryByRole("heading", { name: "Time per epoch" })).toBeNull();
    const table = await screen.findByRole("table", { name: /Error of the predicted epoch time by GPU/ });
    expect(within(table).getByText("Tesla T4")).toBeInTheDocument();
    expect(within(table).getByText("Tesla V100")).toBeInTheDocument();
  });

  it("sets the predictor against the real runs, one machine at a time", async () => {
    const preds = runPredictions([prediction("r1"), prediction("x", { gpu: "Tesla V100", error_pct: 90, predicted_s: 190, measured_s: 100 })]);
    mockApi({ ...API, "/api/predictor/runs": preds });
    renderAt("/predictor?view=runs");
    const table = await screen.findByRole("table", { name: /Predicted and measured epoch time of every run/ });
    // Chosen GPU first: only its run is listed, and the others are one choice away.
    expect(within(table).getAllByRole("row")).toHaveLength(2);
    await userEvent.selectOptions(screen.getByLabelText("Machine"), "all");
    expect(await screen.findByText(/come from different machines/)).toBeInTheDocument();
    expect(within(screen.getByRole("table", { name: /Predicted and measured epoch time of every run/ })).getAllByRole("row")).toHaveLength(3);
  });

  it("shows the short training of a report, and says when the loss never fell", async () => {
    const study = { pretrained: false, suggested_lr: null, min_loss_lr: 0.0026, diverged_lr: 0.18, suggested_batch: 128, noise_images: 1024, lr_curve: [{ x: 1e-7, loss: 0.7 }, { x: 0.0026, loss: 0.3 }], steps: [{ x: 1, loss: 0.72 }] };
    mockApi({ ...API, "/api/predictor/benchmarks/benchmark_04062026_173251": { ...benchmark(), study } });
    renderAt("/predictor?view=benchmark");
    expect(await screen.findByText("Short test training")).toBeInTheDocument();
    expect(screen.getByText("The loss did not clearly fall")).toBeInTheDocument();
    expect(screen.getAllByText("2.6e-3")[0]).toBeInTheDocument();
    expect(screen.getByText(/a network with random weights/)).toBeInTheDocument();
    expect(screen.getByText("Suggested batch")).toBeInTheDocument();
    expect(screen.getByText("128")).toBeInTheDocument();
  });

  it("lists the benchmark reports, or says how to make one", async () => {
    mockApi(API);
    renderAt("/predictor?view=benchmark");
    expect(await screen.findByText("vit_base on T4, measured: up to 71 img/s.")).toBeInTheDocument();
    expect(screen.getByText("Distributed scaling")).toBeInTheDocument();
    vi.unstubAllGlobals();
    vi.stubGlobal("matchMedia", () => ({ matches: false }));
    expect(screen.queryByText("Short test training")).not.toBeInTheDocument();
    mockApi({ ...API, "/api/predictor/benchmarks": [] });
    renderAt("/predictor?view=benchmark");
    expect(await screen.findByText(/There are no benchmark reports/)).toBeInTheDocument();
  });

  it("says why the form cannot be answered", async () => {
    mockApi({ ...API, "/api/predictor/estimate": () => ({ detail: "x" }) });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: string) =>
        input.startsWith("/api/predictor/estimate")
          ? new Response(JSON.stringify({ detail: "timm cannot build or profile 'nope'." }), { status: 422 })
          : new Response(JSON.stringify((API as Record<string, unknown>)[new URL(input, "http://x").pathname] ?? {}), { status: 200 }),
      ),
    );
    renderAt("/predictor?model=nope");
    expect(await screen.findByText("timm cannot build or profile 'nope'.")).toBeInTheDocument();
  });

  it("is in the side bar after Compare", async () => {
    mockApi(API);
    renderAt("/predictor");
    const nav = await screen.findByRole("navigation", { name: "Main" });
    expect(within(nav).getAllByRole("link").map((a) => a.textContent).slice(0, 5)).toEqual(["Runs", "Active", "Compare", "Launch", "Predictor"]);
  });
});

const JOB: BenchmarkJob = {
  id: "22122026_101010_ab12", status: "running", stopped: false, model: "vit_tiny_patch16_224", config: "configs/train.yaml", precision: "amp",
  batch_sizes: [16, 32], gpu: 0, started: 1_800_000_000, step: 1, steps: 2, batch: 16, report: null, error: "", command: "python -u scripts/benchmark.py",
};

describe("Measure this machine", () => {
  const PAGE = { ...API, "/api/launch/options": launchOptions(), "/api/benchmarks": [] as BenchmarkJob[] };
  const posts = () => vi.mocked(fetch).mock.calls.filter(([, init]) => init?.method === "POST");

  it("asks for the benchmark with the values of the config and the batch sizes in order", async () => {
    const isPost = () => vi.mocked(fetch).mock.lastCall![1]?.method === "POST";
    mockApi({ ...PAGE, "/api/benchmarks": () => (isPost() ? JOB : posts().length ? [JOB] : []) });
    renderAt("/launch?view=benchmark");
    const sizes = await screen.findByLabelText(/^Batch sizes/);
    await userEvent.clear(sizes);
    await userEvent.type(sizes, "16, x");
    expect(screen.getByRole("button", { name: "Measure" })).toBeDisabled();
    await userEvent.clear(sizes);
    await userEvent.type(sizes, "32 16,16");
    await userEvent.click(screen.getByRole("checkbox", { name: "Compare with fp32" }));
    await userEvent.click(screen.getByRole("button", { name: "Measure" }));
    const [url, init] = posts()[0]!;
    expect(url).toBe("/api/benchmarks");
    expect(new Headers(init!.headers).get("X-Paravit-Action")).toBe("benchmark");
    expect(JSON.parse(String(init!.body))).toMatchObject({ config: launchOptions().configs[0]!.path, batch_sizes: [16, 32], compare_precision: true, tracing: false, gpu: 0 });
    // The form gives way to the benchmark in course.
    expect(await screen.findByText("Batch of 16, measurement 1 of 2")).toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: "Benchmark progress" })).toHaveAttribute("aria-valuenow", "33");
    expect(screen.queryByRole("button", { name: "Measure" })).toBeNull(); // hidden, with what was typed
    expect(screen.getByLabelText(/^Batch sizes/)).toHaveValue("32 16,16");
    expect(screen.getByRole("button", { name: "Stop" })).toBeEnabled();
  });

  it("fills the form in with the setup of a run, in fp32 when it recorded no precision", async () => {
    const config = launchOptions().configs.at(-1)!.path;
    const form = { strategy: "single", config, model: "vit_small_patch16_224", batch_size: 48, precision: null, overrides: { "model.img_size": "384", "training.lr": "0.1" } };
    mockApi({ ...PAGE, "/api/launch/prefill": { source: { kind: "run", id: "r1", label: "ViT-S on DermaMNIST" }, form, notes: [] } });
    renderAt("/launch?view=benchmark&measure=r1");
    expect(await screen.findByLabelText(/^Batch sizes/)).toHaveValue("48");
    expect(screen.getByLabelText(/^Model/)).toHaveValue("vit_small_patch16_224");
    expect(screen.getByRole("combobox", { name: "Precision" })).toHaveValue("fp32");
    expect(screen.getByLabelText(/^Config/)).toHaveValue(config);
    expect(screen.getByText(/Filled in from ViT-S on DermaMNIST/)).toBeInTheDocument();
    expect(screen.getByText("With the options that run changed: model.img_size=384.")).toBeInTheDocument();
  });

  it("opens the new report when it ends", async () => {
    let job = JOB;
    mockApi({ ...PAGE, "/api/benchmarks": () => [job] });
    renderAt("/launch?view=benchmark");
    await screen.findByText("Batch of 16, measurement 1 of 2");
    job = { ...JOB, status: "finished", step: 2, report: "benchmark_04062026_173251" };
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent("bench=benchmark_04062026_173251"), { timeout: 4000 });
    expect(await screen.findByText("vit_base on T4, measured: up to 71 img/s.")).toBeInTheDocument();
  });

  it("is reached from the training form and from the reports", async () => {
    mockApi(PAGE);
    renderAt("/predictor?view=benchmark");
    await userEvent.click(await screen.findByRole("link", { name: "Measure this machine" }));
    expect(await screen.findByLabelText(/^Batch sizes/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Training" }));
    expect(screen.getByTestId("where")).toHaveTextContent("/launch");
    expect(screen.queryByLabelText(/^Batch sizes/)).toBeNull();
  });

  it("says why the last one failed, and only reads in read-only mode", async () => {
    mockApi({ ...PAGE, "/api/launch/options": launchOptions({ read_only: true }), "/api/benchmarks": [{ ...JOB, status: "failed", error: "[error] no split" }] });
    renderAt("/launch?view=benchmark");
    expect(await screen.findByText("The last benchmark failed: [error] no split")).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Measure" })).toBeDisabled();
    expect(screen.getByText(/read-only mode: you can see the form/)).toBeInTheDocument();
  });
});

describe("Predict this configuration", () => {
  const SETUP = (available: boolean) =>
    available
      ? { available: true, reason: "", params: { ...options().defaults, gpu: "Tesla V100", img_size: 512 }, notes: [] }
      : { available: false, reason: "The run does not record the GPU.", params: null, notes: [] };

  it("opens the Predictor with the values of the run", async () => {
    mockApi({ [`/api/runs/${ID}`]: runDetail(), [`/api/runs/${ID}/prediction`]: SETUP(true), ...API });
    renderAt(`/runs/${ID}`);
    const link = await screen.findByRole("link", { name: "Predict this configuration" });
    expect(link.getAttribute("href")).toContain("/predictor?");
    expect(link.getAttribute("href")).toContain("gpu=Tesla+V100");
    expect(link.getAttribute("href")).toContain("img_size=512");
  });

  it("says what a run does not record instead of a dead link", async () => {
    mockApi({ [`/api/runs/${ID}`]: runDetail(), [`/api/runs/${ID}/prediction`]: SETUP(false), ...API });
    renderAt(`/runs/${ID}`);
    expect(await screen.findByText(/cannot take this run: the run does not record the GPU/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Predict this configuration" })).toBeNull();
  });
});
