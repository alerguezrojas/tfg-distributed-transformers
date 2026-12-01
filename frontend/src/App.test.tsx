import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "./App";
import { runDetail, runLayers, runRow } from "./test/fixtures";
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
    const link = await screen.findByRole("link", { name: "resnet50 (1 Dec)" });
    expect(link).toHaveAttribute("href", "/runs/a");
    expect(screen.getByRole("link", { name: "vit_tiny (2 Dec)" })).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText("Filter runs"), "resnet");
    expect(screen.queryByRole("link", { name: "vit_tiny (2 Dec)" })).not.toBeInTheDocument();
    expect(screen.getByText(/1 of 2 runs/)).toBeInTheDocument();
  });

  it("sorts by a column when its header is clicked", async () => {
    mockApi({ "/api/runs": rows });
    renderAt("/runs");
    await screen.findByRole("link", { name: "resnet50 (1 Dec)" });
    await userEvent.click(screen.getByRole("button", { name: "Best val" }));
    const first = () => within(screen.getAllByRole("row")[1]!).getAllByRole("link")[0];
    expect(first()).toHaveTextContent("vit_tiny"); // descending: 0.9 first
    await userEvent.click(screen.getByRole("button", { name: /Best val/ }));
    expect(first()).toHaveTextContent("resnet50");
  });
});

describe("Run page", () => {
  it("shows the verdict, the metrics and the layer heatmaps with their reading", async () => {
    mockApi({
      "/api/runs/01122026_100000": runDetail(),
      "/api/runs/01122026_100000/layers": runLayers(),
    });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByText("Finished in 2 min. Best val AUC 0.915.")).toBeInTheDocument();
    expect(screen.getByText("Overfitting since epoch 2")).toBeInTheDocument();
    expect(screen.getByText("0.915", { selector: "dd" })).toBeInTheDocument();

    expect(await screen.findByRole("button", { name: "Weight-gradient norm" })).toBeInTheDocument();
    expect(screen.getByText(/How to read it/)).toBeInTheDocument();
    expect(screen.getByText(/log scale/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Weight norm" }));
    expect(screen.queryByText(/log scale/)).not.toBeInTheDocument();
  });

  it("says so when the run recorded no layer statistics", async () => {
    mockApi({ "/api/runs/01122026_100000": { ...runDetail(), has_layers: false } });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByText("This run did not record layer statistics.")).toBeInTheDocument();
  });

  it("handles an unknown run", async () => {
    mockApi({});
    renderAt("/runs/99999999_999999");
    expect(await screen.findByText("This run does not exist.")).toBeInTheDocument();
  });
});
