import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import type { CamEvolution, DynamicsView, EmbeddingView } from "../../lib/api";
import { ThemeProvider } from "../../lib/theme";
import { CamStrip } from "../overview/CamStrip";
import { DynamicsView as DynamicsPanel } from "./DynamicsView";
import { EmbeddingsView } from "./EmbeddingsView";

// ECharts needs a canvas, which jsdom does not have: the options are checked in monitorCharts.test.ts.
vi.mock("../EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ID = "r1";
let urls: string[] = [];

function mockApi(routes: Record<string, unknown | ((url: URL) => unknown)>) {
  urls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string) => {
      urls.push(input);
      const url = new URL(input, "http://localhost");
      const hit = routes[url.pathname];
      if (hit === undefined) return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      return new Response(JSON.stringify(typeof hit === "function" ? hit(url) : hit), { status: 200 });
    }),
  );
}

function show(ui: React.ReactNode) {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 10_000, refetchOnWindowFocus: false } });
  return render(
    <ThemeProvider>
      <Providers client={client}>{ui}</Providers>
    </ThemeProvider>,
  );
}

beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })));
afterEach(() => vi.unstubAllGlobals());

const embeddings = (over: Partial<EmbeddingView> = {}): EmbeddingView => ({
  available: true,
  epoch: 3,
  epochs: [1, 3],
  classes: ["a", "b"],
  task: "multiclass",
  method: "pca",
  umap_available: false,
  note: null,
  points: [
    { pos: 0, x: 0.1, y: 0.2, true: "a", pred: "a", true_group: "a", pred_group: "a", correct: true },
    { pos: 1, x: -0.1, y: 0.3, true: "b", pred: "a", true_group: "b", pred_group: "a", correct: false },
  ],
  ...over,
});

describe("Embeddings", () => {
  it("draws the projection of the best epoch and asks for it by method", async () => {
    mockApi({ [`/api/runs/${ID}/embeddings`]: embeddings() });
    show(<EmbeddingsView runId={ID} />);
    expect(await screen.findByText("PCA of the embeddings, epoch 3")).toBeInTheDocument();
    expect(screen.getByTestId("chart")).toHaveTextContent("Scatter of the PCA projection of the embeddings at epoch 3");
    expect(screen.getByText("2 monitored samples")).toBeInTheDocument();
    expect(screen.getByText(/Every epoch is projected on its own axes/)).toBeInTheDocument();
    expect(urls.find((u) => u.includes("/embeddings"))).toContain("method=pca");
  });

  it("asks for UMAP when chosen and shows the server's note when it fell back to PCA", async () => {
    mockApi({
      [`/api/runs/${ID}/embeddings`]: (u: URL) => embeddings(u.searchParams.get("method") === "umap" ? { note: "UMAP is not installed (`pip install umap-learn`); showing PCA." } : {}),
    });
    show(<EmbeddingsView runId={ID} />);
    await screen.findByText("PCA of the embeddings, epoch 3");
    await userEvent.click(screen.getByRole("button", { name: "UMAP" }));
    expect(await screen.findByText(/UMAP is not installed/)).toBeInTheDocument();
    expect(urls.some((u) => u.includes("method=umap"))).toBe(true);
  });

  it("goes back to the default epoch when the chosen one no longer has embeddings", async () => {
    urls = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: string) => {
        urls.push(input);
        const asked = new URL(input, "http://localhost").searchParams.get("epoch");
        return asked === "2"
          ? new Response(JSON.stringify({ detail: "Epoch 2 has no stored data" }), { status: 400 })
          : new Response(JSON.stringify(embeddings({ epochs: [1, 2, 3] })), { status: 200 });
      }),
    );
    show(<EmbeddingsView runId={ID} />);
    await screen.findByText("PCA of the embeddings, epoch 3");
    fireEvent.change(screen.getByRole("slider"), { target: { value: "1" } });
    await waitFor(() => expect(urls.some((u) => u.includes("epoch=2"))).toBe(true));
    await waitFor(() => expect(screen.queryByText(/no stored data/)).toBeNull());
    expect(await screen.findByText("PCA of the embeddings, epoch 3")).toBeInTheDocument();
  });

  it("gives the reason when the run has no embeddings", async () => {
    mockApi({ [`/api/runs/${ID}/embeddings`]: embeddings({ available: false, reason: "This run did not save embeddings. Enable them with `monitor.embeddings: true`.", points: [] }) });
    show(<EmbeddingsView runId={ID} />);
    expect(await screen.findByText(/did not save embeddings/)).toBeInTheDocument();
    expect(screen.queryByTestId("chart")).toBeNull();
  });
});

const dynamics = (over: Partial<DynamicsView> = {}): DynamicsView => ({
  available: true,
  epochs: [1, 2, 3],
  classes: ["a", "b"],
  task: "multiclass",
  threshold: 0.5,
  variability_cut: 0.2,
  confidence_cut: 0.5,
  counts: { easy: 1, ambiguous: 1, hard: 2 },
  has_thumbs: true,
  samples: [
    { pos: 0, true: "a", pred: "b", correct: false, confidence: 0.2, variability: 0.05, correctness: 0, region: "hard" },
    { pos: 1, true: "b", pred: "b", correct: true, confidence: 0.9, variability: 0.02, correctness: 1, region: "easy" },
    { pos: 2, true: "a", pred: "a", correct: true, confidence: 0.5, variability: 0.4, correctness: 0.66, region: "ambiguous" },
    { pos: 3, true: "b", pred: "a", correct: false, confidence: 0.1, variability: 0.03, correctness: 0, region: "hard" },
  ],
  flips: [
    { epoch: 2, to_wrong: 1, to_right: 2 },
    { epoch: 3, to_wrong: 0, to_right: 1 },
  ],
  ...over,
});

describe("Dynamics", () => {
  it("shows the counts of each region and lists the hard samples first, with the label warning", async () => {
    mockApi({ [`/api/runs/${ID}/dynamics`]: dynamics() });
    show(<DynamicsPanel runId={ID} />);
    expect(await screen.findByText("Data cartography")).toBeInTheDocument();
    expect(screen.getAllByTestId("chart")).toHaveLength(2);
    const counts = screen.getByText("Hard", { selector: "dt" }).closest("div")!;
    expect(within(counts).getByText("2")).toBeInTheDocument();
    expect(screen.getByText(/candidates for a wrong label/)).toBeInTheDocument();
    const items = screen.getAllByRole("listitem");
    expect(items.map((li) => li.textContent)).toEqual([
      expect.stringContaining("Sample 3, true b"),
      expect.stringContaining("Sample 0, true a"),
    ]);
    // The thumbnail comes from the existing sample image route.
    expect(screen.getByAltText("Sample 3, true class b")).toHaveAttribute("src", expect.stringContaining(`/api/runs/${ID}/errors/samples/3/image`));
  });

  it("changes the list with the region and drops the label warning outside Hard", async () => {
    mockApi({ [`/api/runs/${ID}/dynamics`]: dynamics() });
    show(<DynamicsPanel runId={ID} />);
    await screen.findByText("Data cartography");
    const region = screen.getByRole("group", { name: "Region" });
    await userEvent.click(within(region).getByRole("button", { name: "Easy" }));
    await waitFor(() => expect(screen.queryByText(/candidates for a wrong label/)).toBeNull());
    expect(screen.getAllByRole("listitem").map((li) => li.textContent)).toEqual([expect.stringContaining("Sample 1, true b")]);
  });

  it("leaves out the images when the monitor kept no thumbnails", async () => {
    mockApi({ [`/api/runs/${ID}/dynamics`]: dynamics({ has_thumbs: false }) });
    show(<DynamicsPanel runId={ID} />);
    await screen.findByText("Data cartography");
    expect(screen.queryByRole("img")).toBeNull();
  });

  it("says what is needed when there are fewer than two inspected epochs", async () => {
    mockApi({ [`/api/runs/${ID}/dynamics`]: dynamics({ available: false, reason: "Cartography needs at least two inspected epochs.", samples: [], flips: [] }) });
    show(<DynamicsPanel runId={ID} />);
    expect(await screen.findByText(/needs at least two inspected epochs/)).toBeInTheDocument();
    expect(screen.queryByTestId("chart")).toBeNull();
  });
});

const evolution = (k: number): CamEvolution => ({
  index: k,
  pos: 4,
  label: k,
  classes: ["ISUP 0", "ISUP 1"],
  total: 10,
  epochs: [
    { epoch: 1, cam_class: 1 },
    { epoch: 5, cam_class: null },
  ],
});

describe("Grad-CAM evolution of a case", () => {
  it("asks for nothing until it is opened, then shows a map per epoch with the class it explains", async () => {
    mockApi({ [`/api/runs/${ID}/cases/1/evolution`]: evolution(1) });
    show(<CamStrip runId={ID} k={1} />);
    expect(urls).toEqual([]);
    await userEvent.click(screen.getByText("Where it looked at each epoch"));
    const map = await screen.findByAltText("Epoch 1, explains ISUP 1");
    expect(map.getAttribute("src")).toContain(`/api/runs/${ID}/cases/1/image`);
    expect(map.getAttribute("src")).toContain("layer=cam");
    expect(map.getAttribute("src")).toContain("epoch=1");
    expect(screen.getByText("Epoch 5, class not stored")).toBeInTheDocument();
    expect(screen.getByText(/Showing 2 of the 10 epochs that stored a map, evenly spaced\./)).toBeInTheDocument();
  });
});
