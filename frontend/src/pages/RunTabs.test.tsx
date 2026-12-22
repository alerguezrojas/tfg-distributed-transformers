import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import { NO_SYSTEM, runDetail, runLog, runRow, trainingView } from "../test/fixtures";

// ECharts needs a canvas, which jsdom does not have: the options are checked in training.test.ts.
vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ID = "01122026_100000";
const RUN = `/api/runs/${ID}`;

function mockApi(routes: Record<string, unknown>) {
  const fetchMock = vi.fn(async (url: string) =>
    url in routes
      ? new Response(JSON.stringify(routes[url]), { status: 200 })
      : new Response(JSON.stringify({ detail: "Run not found" }), { status: 404 }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const calls = (m: ReturnType<typeof mockApi>, url: string) => m.mock.calls.filter(([u]) => u === url).length;

function renderAt(path: string) {
  return render(
    <ThemeProvider>
      <Providers client={createQueryClient()}>
        <MemoryRouter initialEntries={[path]}>
          <AppRoutes />
        </MemoryRouter>
      </Providers>
    </ThemeProvider>,
  );
}

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const detail = { ...runDetail(), has_layers: false };

describe("run tabs", () => {
  it("offers to relaunch the run with changes", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/training`]: trainingView() });
    renderAt(`/runs/${ID}/training`);
    expect(await screen.findByRole("link", { name: "Relaunch with changes" })).toHaveAttribute("href", `/launch?from=run:${detail.run.id}`);
  });

  it("offers Overview, Training, Errors, Inside the model and Log, and the Console only while it trains", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/training`]: trainingView() });
    renderAt(`/runs/${ID}/training`);
    const nav = within(await screen.findByRole("navigation", { name: "Run pages" }));
    expect(nav.getAllByRole("link").map((a) => a.textContent)).toEqual(["Overview", "Training", "Errors", "Inside the model", "Log"]);
    expect(nav.getByRole("link", { name: "Training" })).toHaveAttribute("aria-current", "page");
    expect(nav.getByRole("link", { name: "Log" })).toHaveAttribute("href", `${RUN.replace("/api", "")}/log`);
  });
});

describe("Training tab", () => {
  it("shows the curves first and the views without data last, dimmed, with the option that produces them", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/training`]: trainingView({ system: NO_SYSTEM }) });
    renderAt(`/runs/${ID}/training`);
    const views = within(await screen.findByRole("group", { name: "Training view" }));
    expect(views.getAllByRole("button").map((b) => b.textContent)).toEqual(["Curves", "Replay", "Pace", "System"]);
    expect(views.getByRole("button", { name: "Curves" })).toHaveAttribute("aria-pressed", "true");
    expect(views.getByRole("button", { name: "System" }).className).toContain("opacity-60");
    expect(screen.getAllByTestId("chart").map((c) => c.textContent)).toEqual([
      "Training and validation loss by epoch",
      "Validation metrics by epoch",
    ]);
    // Each chart has a CSV button and its table.
    expect(screen.getByRole("button", { name: "Download Loss as CSV" })).toBeInTheDocument();

    await userEvent.click(views.getByRole("button", { name: "System" }));
    expect(screen.getByText("Needs --trace with monitor.system_interval_s above 0.")).toBeInTheDocument();
    expect(screen.queryByTestId("chart")).not.toBeInTheDocument();
  });

  it("puts a view without data after the ones that have it, whatever its place", async () => {
    const t = trainingView();
    mockApi({ [RUN]: detail, [`${RUN}/training`]: { ...t, pace: { ...t.pace, available: false, epochs: null } } });
    renderAt(`/runs/${ID}/training`);
    const views = within(await screen.findByRole("group", { name: "Training view" }));
    expect(views.getAllByRole("button").map((b) => b.textContent)).toEqual(["Curves", "Replay", "System", "Pace"]);
    await userEvent.click(views.getByRole("button", { name: "Pace" }));
    expect(screen.getByText("Needs an epoch time or --layers batch-monitor.")).toBeInTheDocument();
  });

  it("draws the pace per epoch and says what the per-batch charts need", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/training`]: trainingView() });
    renderAt(`/runs/${ID}/training?view=pace`);
    expect(await screen.findByText(/Compute-bound: only 5% of the time/)).toBeInTheDocument();
    expect(screen.getAllByTestId("chart").map((c) => c.textContent)).toEqual([
      "Seconds per epoch",
      "Samples per second by epoch",
      "DataLoader wait by epoch",
    ]);
    const band = within(screen.getByRole("region", { name: "Pace of the run" }));
    expect(band.getByText("12.0 s")).toBeInTheDocument(); // mean of 11, 12 and 13
    expect(band.getByText("200")).toBeInTheDocument();
    expect(screen.getByText("Per batch: needs --layers batch-monitor.")).toBeInTheDocument();
  });

  it("shows the system load with its figures and one chart per series that has data", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/training`]: trainingView() });
    renderAt(`/runs/${ID}/training?view=system`);
    const band = within(await screen.findByRole("region", { name: "System load of the run" }));
    expect(band.getByText("20%")).toBeInTheDocument();
    expect(band.getByText("300 MB")).toBeInTheDocument();
    expect(band.getByText("of 1,000 MB")).toBeInTheDocument();
    expect(band.getByText("100 W")).toBeInTheDocument();
    expect(band.getByText("0.11 Wh")).toBeInTheDocument();
    expect(screen.getAllByTestId("chart").map((c) => c.textContent)).toEqual([
      "GPU utilisation over time",
      "GPU memory used over time",
      "GPU power over time",
      "GPU temperature over time",
      "CPU (whole machine) over time",
      "RAM used (machine) over time",
      "Training process memory over time",   // the process CPU was never reported: no chart
    ]);
  });
});

describe("Log tab", () => {
  const log = runLog();

  it("lists every setting and the command, and filters them", async () => {
    mockApi({
      [RUN]: { ...detail, command: "uv run paravit.py train", settings: [{ name: "training.lr", value: "0.0001" }, { name: "model.name", value: "vit_tiny" }] },
      [`${RUN}/log?lines=5000`]: log,
    });
    renderAt(`/runs/${ID}/log`);
    expect(await screen.findByText("uv run paravit.py train")).toBeInTheDocument();
    expect(screen.getByText("training.lr")).toBeInTheDocument();
    expect(screen.getByText("3 settings")).toBeInTheDocument(); // the run id plus the two
    await userEvent.type(screen.getByLabelText("Filter settings"), "vit");
    expect(screen.queryByText("training.lr")).not.toBeInTheDocument();
    expect(screen.getByText("1 of 3 settings")).toBeInTheDocument();
  });

  it("shows the log with its anomalies, marks the matches and can keep only those lines", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/log?lines=5000`]: log });
    renderAt(`/runs/${ID}/log`);
    expect(await screen.findByText(/1 log line reports an anomaly/)).toBeInTheDocument();
    const box = within(screen.getByRole("log", { name: "Training log" }));
    expect(box.getAllByText(/Epoch \d\/3/)).toHaveLength(2);
    expect(screen.getByText("4 lines")).toBeInTheDocument();

    // Finding marks the match and keeps every line.
    await userEvent.type(screen.getByLabelText("Find in the log"), "epoch 2");
    expect(screen.getByText("1 of 1")).toBeInTheDocument();
    expect(box.getByText("Epoch 2").tagName).toBe("MARK");
    expect(box.getByText(/Iniciando/)).toBeInTheDocument();

    // "Only matching lines" is the filter.
    await userEvent.click(screen.getByRole("checkbox", { name: "Only matching lines" }));
    expect(screen.getByText("1 of 4 lines match")).toBeInTheDocument();
    expect(box.queryByText(/Iniciando/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download shown lines" })).toBeEnabled();
  });

  it("goes through the matches with next and previous, wrapping around, and counts them", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/log?lines=5000`]: log });
    renderAt(`/runs/${ID}/log`);
    await screen.findByRole("log", { name: "Training log" });
    await userEvent.type(screen.getByLabelText("Find in the log"), "epoch");
    expect(screen.getByText("1 of 2")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Next match" }));
    expect(screen.getByText("2 of 2")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Next match" }));
    expect(screen.getByText("1 of 2")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Previous match" }));
    expect(screen.getByText("2 of 2")).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Find in the log"), " zzz");
    expect(screen.getByText("No matches")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Next match" })).toBeDisabled();
  });

  it("wraps long lines by default, with a switch, and jumps between warnings and errors", async () => {
    const lines = ["start", "[WARNING] first", "middle", "[ERROR] second", "end"];
    mockApi({ [RUN]: detail, [`${RUN}/log?lines=5000`]: runLog({ lines, total_lines: 5, anomalies: [], n_anomalies: 0 }) });
    renderAt(`/runs/${ID}/log`);
    const log = await screen.findByRole("log", { name: "Training log" });
    const wrap = screen.getByRole("checkbox", { name: "Wrap lines" });
    expect(wrap).toBeChecked();
    expect(within(log).getByText("start")).toHaveClass("whitespace-pre-wrap");
    await userEvent.click(wrap);
    expect(within(log).getByText("start")).toHaveClass("whitespace-pre");
    expect(within(log).getByText("start")).not.toHaveClass("whitespace-pre-wrap");

    const row = (text: string) => within(log).getByText(text).closest("[data-pos]")!;
    const next = screen.getByRole("button", { name: "Next warning or error" });
    await userEvent.click(next);
    expect(row("[WARNING] first")).toHaveClass("bg-accent-soft");
    await userEvent.click(next);
    expect(row("[ERROR] second")).toHaveClass("bg-accent-soft");
    expect(row("[WARNING] first")).not.toHaveClass("bg-accent-soft");
    await userEvent.click(next); // no more after the last one: it stays there
    expect(row("[ERROR] second")).toHaveClass("bg-accent-soft");
    await userEvent.click(screen.getByRole("button", { name: "Previous warning or error" }));
    expect(row("[WARNING] first")).toHaveClass("bg-accent-soft");
    expect(screen.getByRole("button", { name: "Start" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "End" })).toBeEnabled();
  });

  it("has nothing to jump to when the log has no warnings or errors", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/log?lines=5000`]: runLog({ lines: ["a", "b"], total_lines: 2, anomalies: [], n_anomalies: 0 }) });
    renderAt(`/runs/${ID}/log`);
    await screen.findByRole("log", { name: "Training log" });
    expect(screen.getByRole("button", { name: "Next warning or error" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Previous warning or error" })).toBeDisabled();
  });

  it("says it shows only the tail of a long log, and offers more", async () => {
    mockApi({
      [RUN]: detail,
      [`${RUN}/log?lines=5000`]: runLog({ lines: ["l8", "l9", "l10"], first_line: 8, total_lines: 10, truncated: true, anomalies: [], n_anomalies: 0 }),
    });
    renderAt(`/runs/${ID}/log`);
    expect(await screen.findByText(/Only the last 3 are shown, from line 8/)).toBeInTheDocument();
    expect(screen.getByText("last 3 of 10 lines")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Load up to 20,000 lines/ })).toBeInTheDocument();
  });

  it("explains a log the server does not serve", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/log?lines=5000`]: runLog({ available: false, lines: [], note: "train.log is 2.0 GB, over the 1.0 GB the web reads" }) });
    renderAt(`/runs/${ID}/log`);
    expect(await screen.findByText(/over the 1.0 GB the web reads/)).toBeInTheDocument();
  });
});

describe("live refresh", () => {
  const running = {
    ...detail,
    run: runRow({ state: "running", state_label: "Running", tone: "info" }),
    live: { epoch: 2, epochs: 3, batch: 5, n_batches: 10 },
  };

  it("refreshes a running run every 5 s and shows where it is", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const m = mockApi({ [RUN]: running, [`${RUN}/training`]: trainingView({ live: true }) });
    renderAt(`/runs/${ID}/training`);
    expect(await screen.findByText("Live")).toBeInTheDocument();
    expect(screen.getByText("epoch 2 of 3, batch 5 of 10")).toBeInTheDocument();
    expect(calls(m, RUN)).toBe(1);
    expect(calls(m, `${RUN}/training`)).toBe(1);

    await vi.advanceTimersByTimeAsync(5100);
    expect(calls(m, RUN)).toBe(2);
    expect(calls(m, `${RUN}/training`)).toBe(2);
    await vi.advanceTimersByTimeAsync(5000);
    expect(calls(m, `${RUN}/training`)).toBe(3);
  });

  it("refreshes the Log tab too", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const m = mockApi({ [RUN]: running, [`${RUN}/log?lines=5000`]: runLog() });
    renderAt(`/runs/${ID}/log`);
    await screen.findByRole("log", { name: "Training log" });
    await vi.advanceTimersByTimeAsync(5100);
    expect(calls(m, `${RUN}/log?lines=5000`)).toBe(2);
  });

  it("stops asking once the run has finished and shows no Live badge", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const m = mockApi({ [RUN]: detail, [`${RUN}/training`]: trainingView() });
    renderAt(`/runs/${ID}/training`);
    await screen.findByRole("group", { name: "Training view" });
    expect(screen.queryByText("Live")).not.toBeInTheDocument();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(calls(m, RUN)).toBe(1);
    expect(calls(m, `${RUN}/training`)).toBe(1);
  });
});

describe("Replay view", () => {
  const replay = (over: object = {}) => ({
    epochs: [1, 2, 3],
    elapsed_s: [60, 120, 180],
    samples: {
      available: true, reason: null, classes: ["a", "b"], ordinal: false, epochs: [1, 2, 3],
      labels: [0, 1], preds: [[1, 1], [0, 1], [0, 1]], true_prob: [[20, 80], [70, 85], [90, 95]], panel: [0],
      ...over,
    },
  });

  it("follows the slider: sentence, readouts and the sample", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/training`]: trainingView(), [`${RUN}/replay`]: replay() });
    renderAt(`/runs/${ID}/training?view=replay`);
    expect(await screen.findByText(/gets 1 of the 2 monitored samples right/)).toBeInTheDocument();
    expect(screen.getByText("Answers b, wrong")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("slider", { name: "Epoch" }), { target: { value: "1" } });
    expect(screen.getByText(/Since epoch 1, 1 samples came right and 0 went wrong: 2 of 2/)).toBeInTheDocument();
    expect(screen.getByText("Answers a, right")).toBeInTheDocument();
    expect(screen.getByText("Epoch 2 of 3")).toBeInTheDocument();
    expect(screen.getByText("Time: 2 min of 3 min")).toBeInTheDocument();
  });

  it("keeps the curves and says why there are no samples", async () => {
    mockApi({ [RUN]: detail, [`${RUN}/training`]: trainingView(), [`${RUN}/replay`]: replay({ available: false, reason: "No monitor here." }) });
    renderAt(`/runs/${ID}/training?view=replay`);
    expect(await screen.findByText("No monitor here.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Play" })).toBeInTheDocument();
    expect(screen.queryByText("Sample by sample")).not.toBeInTheDocument();
  });
});
