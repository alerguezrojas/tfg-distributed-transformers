import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import type { BestRun } from "../lib/api";
import { runRow } from "../test/fixtures";

vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ROWS = [
  runRow({ id: "live", title: "vit_base, AMP (6 Dec 09:00)", model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", dataset: "panda", metric_name: "QWK", best_val: 0.5, state: "running", state_label: "Running", epochs_done: 3, planned_epochs: 12, duration_s: 600, started_at: "2026-12-06T09:00:00" }),
  runRow({ id: "r1", title: "vit_base, AMP (29 Nov 10:00)", model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", dataset: "panda", metric_name: "QWK", best_val: 0.826, test: 0.8, started_at: "2026-11-29T10:00:00" }),
  runRow({ id: "m1", title: "vit_tiny, AMP (17 Oct 10:00)", model: "vit_tiny_patch16_224", dataset: "medmnist_breast", metric_name: "AUC", best_val: 0.915, started_at: "2026-10-17T10:00:00" }),
];

const BEST: BestRun[] = [
  { dataset: "medmnist_breast", metric_name: "AUC", primary: true, run_id: "m1", title: ROWS[2]!.title, model: "vit_tiny_patch16_224", started_at: "2026-10-17T10:00:00", best_val: 0.915, test: null, n_runs: 1, n_without_metric: 2 },
  { dataset: "panda", metric_name: "QWK", primary: true, run_id: "r1", title: ROWS[1]!.title, model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", started_at: "2026-11-29T10:00:00", best_val: 0.826, test: 0.8, n_runs: 1, n_without_metric: 0 },
];

function mockApi(routes: Record<string, unknown>) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) =>
      url in routes ? new Response(JSON.stringify(routes[url]), { status: 200 }) : new Response(JSON.stringify({ detail: "not found" }), { status: 404 }),
    ),
  );
}

function renderRuns(at = "/runs") {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 10_000, refetchOnWindowFocus: false } });
  return render(
    <ThemeProvider>
      <Providers client={client}>
        <MemoryRouter initialEntries={[at]}>
          <AppRoutes />
        </MemoryRouter>
      </Providers>
    </ThemeProvider>,
  );
}

beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })));
afterEach(() => vi.unstubAllGlobals());

describe("Runs: running now", () => {
  it("lists the runs in progress with their epoch, time and a link to the live page", async () => {
    mockApi({ "/api/runs": ROWS, "/api/runs/best": BEST });
    renderRuns();
    const block = await screen.findByRole("region", { name: "Running now" });
    expect(within(block).getByRole("link", { name: "ViT-B/16 on PANDA" })).toHaveAttribute("href", "/runs/live");
    expect(within(block).getByText("3 of 12 epochs, 10 min elapsed, about 40 min in total")).toBeInTheDocument();
    const bar = within(block).getByRole("progressbar");
    expect(bar).toHaveAttribute("aria-valuenow", "3");
    expect(bar).toHaveAttribute("aria-valuemax", "12");
  });

  it("is not drawn when nothing is running", async () => {
    mockApi({ "/api/runs": ROWS.slice(1), "/api/runs/best": BEST });
    renderRuns();
    await screen.findByRole("button", { name: "PANDA" });
    expect(screen.queryByRole("region", { name: "Running now" })).not.toBeInTheDocument();
  });
});

describe("Runs: notes, tags and the filter in the address", () => {
  const own = { ...ROWS[1]!, note: "Overfitting since epoch 3", tags: ["bueno"], user_note: "The one for the paper" };

  it("shows the user's note before the web's, and filters by tag", async () => {
    mockApi({ "/api/runs": [own, ROWS[2]], "/api/runs/best": BEST });
    renderRuns();
    const row = (await screen.findByText("The one for the paper")).closest("tr")!;
    expect(within(row).getByText("#bueno")).toBeInTheDocument();
    expect(within(row).queryByText(/Overfitting/)).not.toBeInTheDocument();
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Tag" }), "bueno");
    expect(screen.getByText("1 of 2 runs")).toBeInTheDocument();
  });

  it("opens filtered from the address and has no tag filter without tags", async () => {
    mockApi({ "/api/runs": ROWS, "/api/runs/best": BEST });
    renderRuns("/runs?dataset=panda&state=completed");
    expect(await screen.findByText("1 of 3 runs")).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Tag" })).not.toBeInTheDocument();
  });

  it("starts clean from a link to the list", async () => {
    mockApi({ "/api/runs": ROWS, "/api/runs/best": BEST });
    renderRuns();
    await userEvent.type(await screen.findByRole("searchbox"), "vit-b");
    await userEvent.click(screen.getAllByRole("link", { name: "ViT-B/16" }).find((x) => x.closest("tr"))!);
    await userEvent.click(await screen.findByRole("link", { name: "Runs" }));
    expect(await screen.findByRole("searchbox")).toHaveValue("");
  });
});

describe("Runs: a card per dataset", () => {
  const cardOf = async (name: string) => (await screen.findByRole("button", { name })).closest("article")!;

  it("shows the best value of the API with its model and test, and how it was reached", async () => {
    const older = runRow({ id: "r0", dataset: "panda", metric_name: "QWK", best_val: 0.7, started_at: "2026-11-01T10:00:00" });
    mockApi({ "/api/runs": [...ROWS, older], "/api/runs/best": BEST });
    renderRuns();
    const panda = await cardOf("PANDA");
    expect(within(panda).getByText("0.826")).toBeInTheDocument();
    expect(within(panda).getByText("QWK")).toBeInTheDocument();
    expect(within(panda).getByText(", test 0.800")).toBeInTheDocument();
    expect(within(panda).getByRole("link", { name: "ViT-B/16" })).toHaveAttribute("href", "/runs/r1");
    expect(within(panda).getByRole("img", { name: /The 3 runs of the dataset/ })).toBeInTheDocument();
    expect(within(await cardOf("BreastMNIST")).getByText("0.915")).toBeInTheDocument();
  });

  it("says how many runs were left out for not recording the main metric, or that none did", async () => {
    mockApi({ "/api/runs": ROWS, "/api/runs/best": [BEST[0]!, { ...BEST[1]!, metric_name: "F1", primary: false, missing_metric: "QWK" }] });
    renderRuns();
    expect(within(await cardOf("BreastMNIST")).getByText("1 runs, 2 without AUC")).toBeInTheDocument();
    expect(within(await cardOf("PANDA")).getByText(/No run records QWK; compared by F1/)).toBeInTheDocument();
  });

  it("leaves only the runs of the dataset when pressed, and all of them when pressed again", async () => {
    mockApi({ "/api/runs": ROWS, "/api/runs/best": BEST });
    renderRuns();
    const button = await screen.findByRole("button", { name: "BreastMNIST" });
    await userEvent.click(button);
    expect(button).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByLabelText("Dataset")).toHaveValue("medmnist_breast");
    expect(screen.getByText("1 of 3 runs")).toBeInTheDocument();
    await userEvent.click(button);
    expect(screen.getByText("3 runs")).toBeInTheDocument();
  });

  it("leaves the page working when the endpoint fails", async () => {
    mockApi({ "/api/runs": ROWS });
    renderRuns();
    await screen.findByRole("link", { name: "ViT-Ti/16" });
    expect(screen.queryByRole("button", { name: "BreastMNIST" })).not.toBeInTheDocument();
  });
});

describe("Runs: day by day", () => {
  it("heads the runs of each day by date, and says the whole date when sorted by something else", async () => {
    mockApi({ "/api/runs": ROWS, "/api/runs/best": BEST });
    renderRuns();
    expect(await screen.findByRole("rowheader", { name: /29 November/ })).toBeInTheDocument();
    expect(screen.getAllByRole("rowheader")).toHaveLength(3);
    expect(screen.getAllByText("10:00")).toHaveLength(2);
    await userEvent.click(screen.getByRole("button", { name: "Best val" }));
    expect(screen.queryAllByRole("rowheader")).toHaveLength(0);
    expect(screen.getByText(/29 Nov.*10:00/)).toBeInTheDocument();
  });
});

describe("Runs: readable names in the table", () => {
  it("shows the model and the dataset by name, with the id in the tooltip", async () => {
    mockApi({ "/api/runs": ROWS, "/api/runs/best": BEST });
    renderRuns();
    const row = (await screen.findAllByRole("link", { name: "ViT-Ti/16" }))
      .map((l) => l.closest("tr"))
      .find((r): r is HTMLTableRowElement => r !== null)!;
    expect(within(row).getByRole("link", { name: "ViT-Ti/16" })).toHaveAttribute("title", "vit_tiny_patch16_224");
    expect(within(row).getByText("BreastMNIST")).toHaveAttribute("title", "medmnist_breast");
  });

  it("keeps the filters working by id and by name, and the dataset selector by id", async () => {
    mockApi({ "/api/runs": ROWS, "/api/runs/best": BEST });
    renderRuns();
    await screen.findByRole("button", { name: "PANDA" });
    const table = screen.getByLabelText("Filter runs").closest("main")!.querySelector("main > div:last-child table")!;
    const rowsOf = () => within(table as HTMLElement).getAllByRole("checkbox").length;
    expect(rowsOf()).toBe(3);
    await userEvent.type(screen.getByLabelText("Filter runs"), "vit_tiny_patch16");
    expect(rowsOf()).toBe(1);
    await userEvent.clear(screen.getByLabelText("Filter runs"));
    await userEvent.type(screen.getByLabelText("Filter runs"), "ViT-B/16");
    expect(rowsOf()).toBe(2);
    await userEvent.clear(screen.getByLabelText("Filter runs"));
    await userEvent.selectOptions(screen.getByLabelText("Dataset"), "medmnist_breast");
    expect(screen.getByRole("option", { name: "BreastMNIST" })).toBeInTheDocument();
    expect(rowsOf()).toBe(1);
  });
});
