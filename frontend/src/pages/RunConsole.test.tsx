import { act, render, screen, within, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import { runDetail, trainingView } from "../test/fixtures";

vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ID = "01122026_100000";
const RUN = `/api/runs/${ID}`;
const T0 = 1_800_000_000;

/** A stand-in for the browser's EventSource: the test sends the messages. */
class FakeSource {
  static last: FakeSource | null = null;
  static readonly CLOSED = 2;
  readyState = 0;
  closed = false;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  private listeners: Record<string, ((e: { data: string }) => void)[]> = {};
  constructor(readonly url: string) {
    FakeSource.last = this;
  }
  addEventListener(type: string, fn: (e: { data: string }) => void) {
    (this.listeners[type] ??= []).push(fn);
  }
  send(type: string, data: unknown) {
    act(() => this.listeners[type]?.forEach((fn) => fn({ data: JSON.stringify(data) })));
  }
  close() {
    this.closed = true;
  }
}

const ESTIMATE = {
  available: true,
  reason: "",
  gpu: "Tesla V100",
  n_gpus: 1,
  batch_per_gpu: 128,
  img_size: 224,
  precision: "amp",
  epoch_s: 769.2,
  train_epoch_s: 692.3,
  eval_epoch_s: 76.9,
  train_samples_per_s: 1251.1,
  vram_gb: 2.851,
  energy_epoch_wh: 37.3,
  throughput: "three terms",
  bottleneck: "io",
  kind: "validation",
  notes: ["Model profiled automatically"],
};

function renderConsole(estimate: unknown = ESTIMATE, page = "console") {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      if (url === RUN) return new Response(JSON.stringify(runDetail()), { status: 200 });
      if (url === `${RUN}/estimate`) return new Response(JSON.stringify(estimate), { status: 200 });
      if (url === `${RUN}/training`) return new Response(JSON.stringify(trainingView()), { status: 200 });
      return new Response("{}", { status: 404 });
    }),
  );
  return render(
    <ThemeProvider>
      <Providers client={createQueryClient()}>
        <MemoryRouter initialEntries={[`/runs/${ID}/${page}`]}>
          <AppRoutes />
        </MemoryRouter>
      </Providers>
    </ThemeProvider>,
  );
}

const ev = (type: string, dt: number, fields: Record<string, unknown> = {}) => ({ v: 1, type, time: T0 + dt, ...fields });

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  vi.stubGlobal("EventSource", FakeSource);
  FakeSource.last = null;
});
afterEach(() => vi.unstubAllGlobals());

describe("Console", () => {
  it("opens the run's stream and draws what it sends", async () => {
    renderConsole();
    await screen.findByRole("heading", { name: "Console", level: 1 });
    // The page is drawn before its effect opens the stream.
    const source = await waitFor(() => {
      expect(FakeSource.last).not.toBeNull();
      return FakeSource.last!;
    });
    expect(source.url).toBe(`${RUN}/stream`);
    act(() => source.onopen?.());
    expect(screen.getByText("Following live")).toBeInTheDocument();
    source.send("update", {
      events: [
        ev("run_start", 0, { model: "vit_tiny_patch16_224", epochs: 3, select_metric: "auc" }),
        ev("epoch_start", 1, { epoch: 1, epochs: 3 }),
        ev("epoch_end", 21, { epoch: 1, epoch_time_s: 20, val: { auc: 0.912, loss: 0.4 }, best: 0.912, is_best: true }),
        ev("alert", 22, { level: "critical", code: "nan_loss", message: "Loss is NaN", epoch: 1 }),
      ],
      log: [
        { n: 1, text: "Iniciando entrenamiento", anomaly: false },
        { n: 2, text: "gradiente EXPLODE", anomaly: true },
      ],
    });
    expect(screen.getByText("Best AUC")).toBeInTheDocument();
    expect(screen.getAllByText("0.912").length).toBeGreaterThan(0);
    const timeline = within(screen.getByRole("list", { hidden: false }));
    expect(timeline.getByText("Loss is NaN")).toBeInTheDocument();
    expect(timeline.getByText("new best")).toBeInTheDocument();
    expect(screen.getByText("Iniciando entrenamiento")).toBeInTheDocument();
    expect(screen.getByLabelText("Only anomalies (1)")).toBeEnabled();
  });

  it("closes the stream and says how the run ended", async () => {
    renderConsole();
    await screen.findByRole("heading", { name: "Console", level: 1 });
    // The page is drawn before its effect opens the stream.
    const source = await waitFor(() => {
      expect(FakeSource.last).not.toBeNull();
      return FakeSource.last!;
    });
    source.send("update", { events: [ev("run_start", 0), ev("run_end", 5, { status: "failed", error: "CUDA out of memory" })], log: [] });
    source.send("end", { status: "failed" });
    expect(source.closed).toBe(true);
    expect(screen.getAllByText("Run failed").length).toBeGreaterThan(0);
    expect(screen.getByText("CUDA out of memory")).toBeInTheDocument();
  });
});

describe("Console charts and prediction", () => {
  it("draws the batch and GPU charts and sets the prediction next to the measurements", async () => {
    renderConsole();
    await screen.findByRole("heading", { name: "Console", level: 1 });
    // The page is drawn before its effect opens the stream.
    const source = await waitFor(() => {
      expect(FakeSource.last).not.toBeNull();
      return FakeSource.last!;
    });
    act(() => source.onopen?.());
    source.send("update", {
      events: [
        ev("run_start", 0, { model: "matvit_small_patch16_224", epochs: 3, select_metric: "auc", world_size: 1 }),
        ev("epoch_start", 1, { epoch: 1, epochs: 3 }),
        ev("batch", 20, { epoch: 1, batch: 50, n_batches: 100, metrics: { batch_loss: 0.7, running_loss: 0.8, lr: 0.0001, samples_per_s: 1100, step_time_s: 0.1, data_time_s: 0.001 } }),
        ev("system", 25, { gpus: [{ index: 0, name: "Tesla V100", util_pct: 97, mem_used_mb: 3500, mem_total_mb: 32768, power_w: 240, temp_c: 55 }] }),
        ev("epoch_end", 83, { epoch: 1, epoch_time_s: 83, train: { loss: 0.9, samples_per_s: 1135.6, gpu_peak_alloc_mb: 2848.3 }, val: { auc: 0.98, loss: 0.48 }, best: 0.98, is_best: true }),
      ],
      log: [],
    });
    const charts = screen.getAllByTestId("chart").map((c) => c.textContent);
    expect(charts).toEqual(expect.arrayContaining(["Loss per batch", "Learning rate per batch", "GPU utilisation over time", "GPU memory used over time"]));
    expect(screen.getByText("1 batch events (1 drawn)")).toBeInTheDocument();
    expect(screen.getByText(/does not record the split of the step/)).toBeInTheDocument();
    const table = await screen.findByRole("table", { name: "Predicted and measured cost of the run" });
    const rows = within(table).getAllByRole("row").map((r) => r.textContent);
    expect(rows[1]).toContain("769 s");
    expect(rows[1]).toContain("83 s");
    expect(rows[1]).toContain("first epoch only, warm-up included");
    expect(rows[3]).toContain("2.85 GB");
    expect(rows[3]).toContain("2.99 GB");
    expect(rows[3]).toContain("-4.5 %");
    expect(screen.getByText(/limited by the disk/)).toBeInTheDocument();
    expect(screen.getByText("Prediction for 1 × Tesla V100, batch 128 per GPU, 224 px, amp.")).toBeInTheDocument();
  });

  it("shows where the step goes, with the gradient sync in the backward label under DDP", async () => {
    renderConsole();
    await screen.findByRole("heading", { name: "Console", level: 1 });
    // The page is drawn before its effect opens the stream.
    const source = await waitFor(() => {
      expect(FakeSource.last).not.toBeNull();
      return FakeSource.last!;
    });
    source.send("update", {
      events: [
        ev("run_start", 0, { model: "vit_small_patch16_224", epochs: 3, select_metric: "auc", world_size: 2 }),
        ev("batch", 20, { epoch: 1, batch: 50, n_batches: 100, metrics: { step_time_s: 0.2, data_time_s: 0.1, prep_time_s: 0.02, fwd_time_s: 0.06, bwd_time_s: 0.08, opt_time_s: 0.03, other_time_s: 0.01 } }),
      ],
      log: [],
    });
    expect(screen.getAllByTestId("chart").map((c) => c.textContent)).toContain("Where the step goes");
    expect(screen.getByText("Backward (+ gradient sync)")).toBeInTheDocument();
    expect(screen.queryByText(/does not record the split/)).not.toBeInTheDocument();
  });

  it("warns that a split model's peak is the fullest GPU's and tells a finished run without GPU samples", async () => {
    renderConsole({ ...ESTIMATE, bottleneck: "compute" });
    await screen.findByRole("heading", { name: "Console", level: 1 });
    // The page is drawn before its effect opens the stream.
    const source = await waitFor(() => {
      expect(FakeSource.last).not.toBeNull();
      return FakeSource.last!;
    });
    source.send("update", {
      events: [
        ev("run_start", 0, { mode: "pipeline", world_size: 1, epochs: 1 }),
        ev("epoch_end", 60, { epoch: 1, epoch_time_s: 60, train: { samples_per_s: 900, gpu_peak_alloc_mb: 3000 }, val: {} }),
        ev("run_end", 61, { status: "completed" }),
      ],
      log: [],
    });
    source.send("end", { status: "completed" });
    expect(await screen.findByText(/the measured peak is that of the fullest GPU/)).toBeInTheDocument();
    expect(screen.queryByText(/limited by the disk/)).not.toBeInTheDocument();
    expect(screen.getByText("The run recorded no GPU samples.")).toBeInTheDocument();
    expect(screen.getByText("Throughput from: three terms.")).toBeInTheDocument();
  });

  it("says why there is no prediction and asks for the batch monitor", async () => {
    renderConsole({ available: false, reason: "The run does not record the GPU.", notes: [] });
    await screen.findByRole("heading", { name: "Console", level: 1 });
    FakeSource.last!.send("update", { events: [ev("run_start", 0, { epochs: 2 })], log: [] });
    expect(await screen.findByText("The run does not record the GPU.")).toBeInTheDocument();
    expect(screen.getByText(/need the batch monitor/)).toBeInTheDocument();
  });
});

describe("Console errors", () => {
  it("says the server refused the stream instead of inventing an end", async () => {
    renderConsole();
    await screen.findByRole("heading", { name: "Console", level: 1 });
    // The page is drawn before its effect opens the stream.
    const source = await waitFor(() => {
      expect(FakeSource.last).not.toBeNull();
      return FakeSource.last!;
    });
    source.readyState = FakeSource.CLOSED;
    act(() => source.onerror?.());
    expect(screen.getByText("The server refused the stream")).toBeInTheDocument();
    expect(screen.queryByText("Run finished")).not.toBeInTheDocument();
  });

  it("tells a run without events from one still starting", async () => {
    renderConsole();
    await screen.findByRole("heading", { name: "Console", level: 1 });
    // The page is drawn before its effect opens the stream.
    const source = await waitFor(() => {
      expect(FakeSource.last).not.toBeNull();
      return FakeSource.last!;
    });
    source.send("update", { events: [], log: [{ n: 1, text: "Entrenamiento completado", anomaly: false }] });
    source.send("end", { status: "completed" });
    expect(screen.getByText("This run has no event stream: the console only shows its log.")).toBeInTheDocument();
    expect(screen.getByText("Run finished")).toBeInTheDocument();
  });

  it("draws the batches of a run without events in Pace, with no prediction to compare", async () => {
    renderConsole(ESTIMATE, "training?view=pace");
    const source = await waitFor(() => {
      expect(FakeSource.last).not.toBeNull();
      return FakeSource.last!;
    });
    const batch = (n: number) => ({ v: 1, type: "batch", epoch: 1, batch: n, n_batches: 20, metrics: { batch_loss: 1 / n, running_loss: 1, lr: 0.001 } });
    source.send("update", { events: [batch(10), batch(20)], log: [] });
    source.send("end", { status: "completed" });
    expect(screen.getByRole("heading", { name: "Batch by batch" })).toBeInTheDocument();
    expect(screen.getAllByText("Loss per batch").length).toBeGreaterThan(0);
    expect(screen.queryByRole("heading", { name: "Predicted and measured" })).toBeNull();
  });
});
