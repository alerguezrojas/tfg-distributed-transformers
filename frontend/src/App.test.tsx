import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "./App";
import { layerStudy, runAlerts, runDetail, runLayers, runRow } from "./test/fixtures";
import { ThemeProvider } from "./lib/theme";

// ECharts needs a canvas, which jsdom does not have: the charts are checked in charts.test.ts.
vi.mock("./components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

function mockApi(routes: Record<string, unknown>) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      if (url in routes) return new Response(JSON.stringify(routes[url]), { status: 200 });
      return new Response(JSON.stringify({ detail: "Run not found" }), { status: 404 });
    }),
  );
}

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
afterEach(() => vi.unstubAllGlobals());

describe("Runs page", () => {
  const rows = [
    runRow({ id: "a", title: "resnet50 (1 Dec)", dataset: "panda", best_val: 0.7 }),
    runRow({ id: "b", title: "vit_tiny (2 Dec)", dataset: "medmnist_breast", best_val: 0.9 }),
  ];

  it("lists the runs with a link to each and filters them", async () => {
    mockApi({ "/api/runs": rows });
    renderAt("/");
    const link = await screen.findByRole("link", { name: "resnet50" });
    expect(link).toHaveAttribute("href", "/runs/a");
    expect(screen.getByRole("link", { name: "vit_tiny" })).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText("Filter runs"), "resnet");
    expect(screen.queryByRole("link", { name: "vit_tiny" })).not.toBeInTheDocument();
    expect(screen.getByText(/1 of 2 runs/)).toBeInTheDocument();
  });

  it("shows the first problem as a note with its level icon, and nothing when there is none", async () => {
    mockApi({
      "/api/runs": [
        runRow({ id: "a", title: "resnet50 (1 Dec)", note: "Validation loss diverged at epoch 4", note_level: "serious" }),
        runRow({ id: "b", title: "vit_tiny (2 Dec)", note: "Update/weight ratio out of range", note_level: "info" }),
        runRow({ id: "c", title: "vit_small (3 Dec)" }),
      ],
    });
    renderAt("/runs");
    const row = (await screen.findByRole("link", { name: "resnet50" })).closest("tr")!;
    expect(within(row).getByText("Validation loss diverged at epoch 4")).toHaveAttribute("class", expect.stringContaining("truncate"));
    expect(within(row).getByRole("img", { name: "Warning" })).toBeInTheDocument();
    const info = screen.getByRole("link", { name: "vit_tiny" }).closest("tr")!;
    expect(within(info).getByRole("img", { name: "Note" })).toBeInTheDocument();
    const none = screen.getByRole("link", { name: "vit_small" }).closest("tr")!;
    expect(within(none).queryByRole("img", { name: /Warning|Note/ })).not.toBeInTheDocument();
  });

  it("sorts by a column when its header is clicked", async () => {
    mockApi({ "/api/runs": rows });
    renderAt("/runs");
    await screen.findByRole("link", { name: "resnet50" });
    await userEvent.click(screen.getByRole("button", { name: "Best val" }));
    const first = () => within(screen.getAllByRole("row")[1]!).getAllByRole("link")[0];
    expect(first()).toHaveTextContent("vit_tiny"); // descending: 0.9 first
    await userEvent.click(screen.getByRole("button", { name: /Best val/ }));
    expect(first()).toHaveTextContent("resnet50");
  });
});

describe("Run page", () => {
  it("shows the run bar, the verdict, the figures and the notes on the Overview", async () => {
    mockApi({ "/api/runs/01122026_100000": { ...runDetail(), has_layers: false } });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByRole("heading", { level: 1, name: "vit_tiny on medmnist_breast" })).toBeInTheDocument();
    expect(screen.getByText("Finished in 2 min. Best val AUC 0.915.")).toBeInTheDocument();
    // The bar: the run's title, its state and the two pages (the current one is marked).
    expect(screen.getByText("vit_tiny, AMP (1 Dec 10:00)")).toBeInTheDocument();
    expect(screen.getByText("Finished")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Overview" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: "Inside the model" })).toHaveAttribute("href", "/runs/01122026_100000/inside");
    // No pages that do not exist yet.
    expect(screen.queryByRole("link", { name: /Compare|Evaluate/ })).not.toBeInTheDocument();
    // The strip: best metric with its epoch; no test figure while the run has none.
    expect(screen.getByText("Best validation AUC")).toBeInTheDocument();
    expect(screen.getByText("0.915")).toBeInTheDocument();
    expect(screen.getByText("at epoch 3")).toBeInTheDocument();
    expect(screen.queryByText(/^Test AUC/)).not.toBeInTheDocument();
    expect(screen.getByText("2 min")).toBeInTheDocument();
    // The serious problem carries the warning icon; the informative one, the note icon.
    const level = (text: string) => within(screen.getByText(text).closest("li")!).getByRole("img");
    expect(level("Overfitting since epoch 2")).toHaveAttribute("aria-label", "Warning");
    expect(level("Update/weight ratio out of range at epoch 3")).toHaveAttribute("aria-label", "Note");
    // The curves window: the metric first, the loss on its tab; and the settings.
    expect(screen.getByRole("tab", { name: "ROC AUC (macro)" })).toHaveAttribute("aria-selected", "true");
    await userEvent.click(screen.getByRole("tab", { name: "Loss" }));
    expect(screen.getByTestId("chart")).toHaveTextContent("Training and validation loss by epoch");
    expect(screen.getByText("training.lr")).toBeInTheDocument();
    // Without the monitor there is no dark block.
    expect(screen.queryByRole("heading", { name: "Inside the model" })).not.toBeInTheDocument();
  });

  it("shows the test figure once the run has one", async () => {
    mockApi({ "/api/runs/01122026_100000": { ...runDetail(), run: runRow({ test: 0.9 }), has_layers: false } });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByText("Test AUC")).toBeInTheDocument();
    expect(screen.getByText("0.900")).toBeInTheDocument();
  });

  it("lights the dark block from the activation RMS of the blocks, and links to Inside the model", async () => {
    const study = layerStudy();
    study.maps.push({
      ...study.maps[0]!,
      key: "act_rms",
      label: "Activation RMS",
      epochs: [1, 2, 3],
      layers: ["blocks.0", "blocks.1"],
      values: [
        [0.2, 0.2, 0.2],
        [0.3, 1.0, 0.5],
      ],
    });
    mockApi({
      "/api/runs/01122026_100000": runDetail(),
      "/api/runs/01122026_100000/layer-study": study,
    });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByRole("heading", { name: "Inside the model" })).toBeInTheDocument();
    expect(screen.getByText(/Block 1 swings the most, peaking at epoch 2/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Isometric stack of 2 blocks/ })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Inside the model" })).toHaveAttribute("href", "/runs/01122026_100000/inside");
  });

  it("hides the dark block when the model has no activation RMS map", async () => {
    mockApi({
      "/api/runs/01122026_100000": runDetail(),
      "/api/runs/01122026_100000/layer-study": layerStudy(),
    });
    renderAt("/runs/01122026_100000");
    await screen.findByText("Finished in 2 min. Best val AUC 0.915.");
    await screen.findByText("training.lr");
    expect(screen.queryByRole("link", { name: "Open Inside the model" })).not.toBeInTheDocument();
  });

  it("shows the layer heatmaps with their reading on Inside the model", async () => {
    mockApi({
      "/api/runs/01122026_100000": runDetail(),
      "/api/runs/01122026_100000/layers": runLayers(),
    });
    renderAt("/runs/01122026_100000/inside?tab=layer-time");
    expect(await screen.findByRole("heading", { level: 1, name: "Inside the model" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Inside the model" })).toHaveAttribute("aria-current", "page");

    expect(await screen.findByRole("button", { name: "Weight-gradient norm" })).toBeInTheDocument();
    expect(screen.getAllByText(/How to read it/).length).toBeGreaterThan(0);
    expect(screen.getByText(/log scale/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Weight norm" }));
    expect(screen.queryByText(/log scale/)).not.toBeInTheDocument();
  });

  it("says so when the run was trained without the monitor, and still offers the alerts", async () => {
    mockApi({
      "/api/runs/01122026_100000": { ...runDetail(), has_layers: false },
      "/api/runs/01122026_100000/alerts": { ...runAlerts(), alerts: [], summary: [] },
    });
    renderAt("/runs/01122026_100000/inside");
    expect(await screen.findByText(/trained without the monitor/)).toBeInTheDocument();
    expect(screen.getAllByRole("tab")).toHaveLength(1);
    expect(await screen.findByText("No alerts in this run.")).toBeInTheDocument();
  });

  it("shows the readings, the LLRD check and the alerts of Inside the model", async () => {
    mockApi({
      "/api/runs/01122026_100000": runDetail(),
      "/api/runs/01122026_100000/layers": runLayers(),
      "/api/runs/01122026_100000/layer-study": layerStudy(),
      "/api/runs/01122026_100000/alerts": runAlerts(),
    });
    renderAt("/runs/01122026_100000/inside");
    expect(await screen.findByText("Lowest effective rank at the end: 0.03.")).toBeInTheDocument();
    expect(screen.getAllByRole("img", { name: "Warning" }).length).toBeGreaterThan(0);

    expect(await screen.findByRole("button", { name: "Change vs epoch 1" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Change vs epoch 1" }));
    expect(screen.getAllByText(/log10 ratio vs epoch 1/).length).toBeGreaterThan(0);

    await userEvent.click(screen.getByRole("tab", { name: "LLRD check" }));
    expect(await screen.findByText(/Step size follows 80% of the LLRD schedule/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("tab", { name: "Alerts" }));
    expect(await screen.findByText("Gradient spikes from epoch 2")).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "grad_explosion" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Critical" }));
    expect(screen.queryByText("Gradient norm spike")).not.toBeInTheDocument();
  });

  it("explains why the LLRD check does not apply", async () => {
    const study = layerStudy();
    study.llrd = { applicable: false, reason: "Only a ViT has one group per block.", blocks: [], measured: [], schedule: [] };
    mockApi({
      "/api/runs/01122026_100000": runDetail(),
      "/api/runs/01122026_100000/layers": runLayers(),
      "/api/runs/01122026_100000/layer-study": study,
    });
    renderAt("/runs/01122026_100000/inside?tab=llrd");
    expect(await screen.findByText("Only a ViT has one group per block.")).toBeInTheDocument();
  });

  it("handles an unknown run", async () => {
    mockApi({});
    renderAt("/runs/99999999_999999");
    expect(await screen.findByText("This run does not exist.")).toBeInTheDocument();
  });
});
