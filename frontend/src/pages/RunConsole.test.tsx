import { act, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import { runDetail } from "../test/fixtures";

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

function renderConsole() {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) =>
      url === RUN ? new Response(JSON.stringify(runDetail()), { status: 200 }) : new Response("{}", { status: 404 }),
    ),
  );
  return render(
    <ThemeProvider>
      <Providers client={createQueryClient()}>
        <MemoryRouter initialEntries={[`/runs/${ID}/console`]}>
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
    const source = FakeSource.last!;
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
    const source = FakeSource.last!;
    source.send("update", { events: [ev("run_start", 0), ev("run_end", 5, { status: "failed", error: "CUDA out of memory" })], log: [] });
    source.send("end", { status: "failed" });
    expect(source.closed).toBe(true);
    expect(screen.getAllByText("Run failed").length).toBeGreaterThan(0);
    expect(screen.getByText("CUDA out of memory")).toBeInTheDocument();
  });
});

describe("Console errors", () => {
  it("says the server refused the stream instead of inventing an end", async () => {
    renderConsole();
    await screen.findByRole("heading", { name: "Console", level: 1 });
    const source = FakeSource.last!;
    source.readyState = FakeSource.CLOSED;
    act(() => source.onerror?.());
    expect(screen.getByText("The server refused the stream")).toBeInTheDocument();
    expect(screen.queryByText("Run finished")).not.toBeInTheDocument();
  });

  it("tells a run without events from one still starting", async () => {
    renderConsole();
    await screen.findByRole("heading", { name: "Console", level: 1 });
    const source = FakeSource.last!;
    source.send("update", { events: [], log: [{ n: 1, text: "Entrenamiento completado", anomaly: false }] });
    source.send("end", { status: "completed" });
    expect(screen.getByText("This run has no event stream: the console only shows its log.")).toBeInTheDocument();
    expect(screen.getByText("Run finished")).toBeInTheDocument();
  });
});
