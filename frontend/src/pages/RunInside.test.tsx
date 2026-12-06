import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import type { ArchitectureView, EpochMap, LayerStudy, RunAlerts } from "../lib/api";
import { ThemeProvider } from "../lib/theme";
import { EPOCH_MAP, layerStudy, runAlerts, runDetail } from "../test/fixtures";

vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ID = "01122026_100000";
const RUN = `/api/runs/${ID}`;

// Activation RMS of two blocks: block 2 peaks at epoch 2 and comes back down.
const ACT: EpochMap = {
  ...EPOCH_MAP,
  key: "act_rms",
  label: "Activation RMS",
  values: [
    [1, 1.1, 1.2],
    [2, 8, 2.5],
  ],
};

function study(): LayerStudy {
  const s = layerStudy();
  return { ...s, maps: [ACT, ...s.maps] };
}

const ARCH: ArchitectureView = {
  available: true,
  has_spec: true,
  model: "vit_tiny_patch16_224",
  samples: [],
  metrics: [],
  n_blocks: 2,
  table: [
    { Stage: "Patch embedding", Operator: "Conv 16×16, stride 16, 192 channels", "Output shape": "196 × 192", Blocks: "", Parameters: "147.6 k" },
    { Stage: "Transformer encoder", Operator: "2 × (MHA 3 heads + MLP 768, pre-norm)", "Output shape": "197 × 192", Blocks: "2", Parameters: "1.78 M" },
    { Stage: "Head", Operator: "Linear 192 → 2", "Output shape": "2", Blocks: "", Parameters: "386" },
  ],
  findings: [],
};

const ALERTS: RunAlerts = runAlerts();

function mockApi(routes: Record<string, unknown>) {
  const fetchMock = vi.fn(async (url: string) => {
    const path = url.split("?")[0] ?? url;
    return path in routes
      ? new Response(JSON.stringify(routes[path]), { status: 200 })
      : new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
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

const ROUTES = {
  [RUN]: runDetail(),
  [`${RUN}/layer-study`]: study(),
  [`${RUN}/architecture`]: ARCH,
  [`${RUN}/alerts`]: ALERTS,
};

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  window.scrollTo = vi.fn() as unknown as typeof window.scrollTo;
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Inside the model: tour", () => {
  it("opens on the tour with the real network and only the steps this run has data for", async () => {
    mockApi(ROUTES);
    renderAt(`/runs/${ID}/inside`);
    expect(await screen.findByRole("heading", { name: "Inside the model, step by step" })).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "From the image to tokens" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "How big the activations get" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "What the monitor warned about" })).toBeInTheDocument();
    // No step-size, attention or Grad-CAM data in this run: those steps are left out.
    expect(screen.queryByRole("heading", { name: "How far each block moves" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "What the model looks at in one case" })).not.toBeInTheDocument();
    expect(screen.getAllByText(/^Step \d of 3$/)).toHaveLength(3);

    const figure = screen.getByRole("figure", { name: "The network of the run with its 2 blocks" });
    expect(within(figure).getByText("Patch embedding")).toBeInTheDocument();
    expect(within(figure).getByText("Linear 192 to 2")).toBeInTheDocument();
    // 196 patches is a 14 x 14 grid.
    expect(screen.getByText(/cuts the image into 196 patches \(14 × 14\)/)).toBeInTheDocument();
  });

  it("tells where a block peaked, not only where it ended", async () => {
    mockApi(ROUTES);
    renderAt(`/runs/${ID}/inside`);
    expect(await screen.findByText("Block 2 strayed furthest: 2 at epoch 1, a peak of 8 at epoch 2 (× 4), and 2.5 at epoch 3.")).toBeInTheDocument();
    expect(screen.getByText("1 warnings and 0 critical alerts over the run, by epoch. These are the readings in plain words.")).toBeInTheDocument();
  });

  it("goes to the workbench from the last step and keeps it in the URL", async () => {
    mockApi(ROUTES);
    renderAt(`/runs/${ID}/inside`);
    await userEvent.click(await screen.findByRole("button", { name: "Open the workbench" }));
    expect(await screen.findByRole("heading", { name: "Every view of the study" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Workbench" })).toHaveAttribute("aria-pressed", "true");
  });
});

describe("Inside the model: workbench", () => {
  it("links metric, epoch and block: a cell of the grid opens that block at that epoch", async () => {
    mockApi(ROUTES);
    renderAt(`/runs/${ID}/inside?mode=bench&epoch=1&block=1`);
    expect(await screen.findByRole("heading", { name: "Block 1" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Alerts of epoch 1" })).toBeInTheDocument();
    expect(screen.getByText("No alert in this epoch.")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Block 2, epoch 2: 8" }));
    expect(await screen.findByRole("heading", { name: "Block 2" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Alerts of epoch 2" })).toBeInTheDocument();
    expect(screen.getByText("Gradient norm spike")).toBeInTheDocument();
    // The block card compares every block metric with the first epoch.
    const row = screen.getByRole("row", { name: /Activation RMS/ });
    expect(within(row).getByText("8")).toBeInTheDocument();
    expect(within(row).getByText("× 4")).toBeInTheDocument();
  });

  it("picks a block from the network column", async () => {
    mockApi(ROUTES);
    renderAt(`/runs/${ID}/inside?mode=bench`);
    await screen.findByRole("heading", { name: "Block 2" });
    // fireEvent: user-event's pointer simulation does not reach these buttons in jsdom (checked
    // by hand in Chrome, where the click works).
    fireEvent.click(screen.getByRole("button", { name: "Block 1 (blocks.0)" }));
    expect(await screen.findByRole("heading", { name: "Block 1" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Block 1 (blocks.0)" })).toHaveAttribute("aria-pressed", "true");
  });

  it("opens old links with ?tab= on the workbench, at that view", async () => {
    mockApi(ROUTES);
    renderAt(`/runs/${ID}/inside?tab=llrd`);
    expect(await screen.findByText(/Step size follows 80% of the LLRD schedule/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Workbench" })).toHaveAttribute("aria-pressed", "true");
  });
});

describe("Inside the model without the monitor", () => {
  it("has no tour and no workbench, only the alerts", async () => {
    mockApi({ ...ROUTES, [RUN]: { ...runDetail(), has_layers: false } });
    renderAt(`/runs/${ID}/inside`);
    expect(await screen.findByRole("heading", { name: "Inside the model" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Tour" })).not.toBeInTheDocument();
  });
});
