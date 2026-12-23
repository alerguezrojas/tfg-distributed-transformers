import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import { compareView, speedupView } from "../test/compareFixtures";
import { runRow } from "../test/fixtures";

// ECharts needs a canvas, which jsdom does not have: the options are checked in compareCharts.test.ts.
vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ROWS = [
  runRow({ id: "r1", title: "vit_base_patch16_224.augreg2_in21k_ft_in1k, ddp, AMP, 512 px (29 Nov 10:00)", model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", dataset: "panda", env: "kaggle", started_at: "2026-11-29T10:00:00", metric_name: "QWK", best_val: 0.826 }),
  runRow({ id: "r2", title: "vit_base_patch16_224.augreg2_in21k_ft_in1k, ddp, AMP, seed 43, 512 px (29 Nov 11:00)", model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", dataset: "panda", env: "kaggle", started_at: "2026-11-29T11:00:00", metric_name: "QWK", best_val: 0.824 }),
  runRow({ id: "r3", title: "swin_tiny_patch4_window7_224, AMP, 512 px (29 Nov 12:00)", model: "swin_tiny_patch4_window7_224", dataset: "panda", env: "verode", started_at: "2026-11-29T12:00:00", metric_name: "QWK", best_val: 0.806 }),
  runRow({ id: "m1", title: "vit_tiny, AMP (17 Oct 10:00)", model: "vit_tiny_patch16_224", dataset: "medmnist_breast", env: "local", started_at: "2026-10-17T10:00:00" }),
];

let calls: string[] = [];

function mockApi(routes: Record<string, unknown>) {
  calls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      calls.push(url);
      if (url in routes) return new Response(JSON.stringify(routes[url]), { status: 200 });
      return new Response(JSON.stringify({ detail: "Run not found" }), { status: 404 });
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

const COMPARE = "/api/compare?runs=r1%2Cr2%2Cr3";
const SPEEDUP = "/api/compare/speedup?runs=r1%2Cr2%2Cr3";

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
});
afterEach(() => vi.unstubAllGlobals());

describe("Compare page", () => {
  it("opens with the sentence and the table, and the sections below", async () => {
    mockApi({ "/api/runs": ROWS, [COMPARE]: compareView(), [SPEEDUP]: speedupView() });
    renderAt("/compare?runs=r1,r2,r3");
    // The verdict: the template filled with the names that tell the series apart.
    const lead = (await screen.findByText(/leads on validation QWK by 0.020 over/)).closest("p")!;
    expect(lead.textContent).toBe("ViT-B/16, ddp × 2 leads on validation QWK by 0.020 over Swin-T. No paired test predictions to tell whether the gap is real.");
    expect(within(lead).getByText("Swin-T").tagName).toBe("STRONG");

    // The table: readable names, the best of a column marked, identical columns hidden.
    const table = screen.getByRole("table", { name: "Final values of the compared runs" });
    expect(within(table).getByRole("columnheader", { name: "Best val QWK" })).toBeInTheDocument();
    expect(within(table).queryByRole("columnheader", { name: "Status" })).not.toBeInTheDocument();
    expect(within(table).queryByRole("columnheader", { name: "Test QWK" })).not.toBeInTheDocument(); // nobody has it
    const best = within(table).getByText("0.826 ± 0.002");
    expect(best).toHaveClass("font-semibold");
    expect(within(table).getByText("0.806")).not.toHaveClass("font-semibold");
    expect(within(table).getByText("ViT-B/16, ddp, AMP, 512 px × 2")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("checkbox", { name: "Hide identical columns" }));
    expect(within(table).getByRole("columnheader", { name: "Status" })).toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: "Batch" })).toBeInTheDocument();

    // Sections, each chart with its table and a CSV button.
    for (const title of ["Final values", "Metrics at the best epoch", "Curves by epoch", "Speed and efficiency", "Energy", "Class by class"]) {
      expect(await screen.findByRole("heading", { level: 2, name: title })).toBeInTheDocument();
    }
    const charts = await screen.findAllByTestId("chart");
    expect(charts.length).toBeGreaterThanOrEqual(6);
    // One CSV button for the table and one for each chart.
    expect(screen.getAllByRole("button", { name: "Download CSV" }).length).toBe(charts.length + 1);
  });

  it("shows the seed averaging switch and writes the choice in the URL", async () => {
    mockApi({
      "/api/runs": ROWS,
      [COMPARE]: compareView(),
      [SPEEDUP]: speedupView(),
      "/api/compare?runs=r1%2Cr2%2Cr3&aggregate=false": compareView({ aggregated: false }),
    });
    renderAt("/compare?runs=r1,r2,r3");
    const group = await screen.findByRole("group", { name: "Runs that differ only in the seed" });
    expect(within(group).getByRole("button", { name: "Average the seeds" })).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(within(group).getByRole("button", { name: "Each run" }));
    expect(screen.getByTestId("where").textContent).toContain("agg=0");
    expect(calls).toContain("/api/compare?runs=r1%2Cr2%2Cr3&aggregate=false");
  });

  it("keeps the reference in the URL and draws the metrics as differences", async () => {
    mockApi({ "/api/runs": ROWS, [COMPARE]: compareView(), [SPEEDUP]: speedupView() });
    renderAt("/compare?runs=r1,r2,r3");
    await userEvent.selectOptions(await screen.findByRole("combobox", { name: "Reference run" }), "Swin-T, AMP, 512 px");
    expect(screen.getByTestId("where").textContent).toContain("ref=r3");
    expect(await screen.findByText(/Each metric minus the value of Swin-T, AMP, 512 px/)).toBeInTheDocument();
    // The metrics table shows the differences.
    expect(screen.getAllByText("+0.020").length).toBeGreaterThan(0);
  });

  it("starts from the newest runs when the URL names none, and writes them in the URL", async () => {
    mockApi({ "/api/runs": ROWS, "/api/compare?runs=r3%2Cr2": compareView(), "/api/compare/speedup?runs=r3%2Cr2": speedupView() });
    renderAt("/compare");
    await screen.findByRole("heading", { level: 2, name: "Final values" });
    await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/compare?dataset=panda&runs=r3,r2"));
  });

  it("asks for two runs when fewer are selected, and lets you add one", async () => {
    mockApi({ "/api/runs": ROWS, "/api/compare?runs=r1%2Cr3": compareView(), "/api/compare/speedup?runs=r1%2Cr3": speedupView() });
    renderAt("/compare?runs=r1");
    expect(await screen.findByText("Select at least two runs to compare them.")).toBeInTheDocument();
    const list = screen.getByRole("list", { name: "Runs of the dataset" });
    expect(within(list).getAllByRole("checkbox")).toHaveLength(3); // only the runs of PANDA
    await userEvent.click(within(list).getByRole("checkbox", { name: /Swin-T/ }));
    expect(screen.getByTestId("where").textContent).toBe("/compare?dataset=panda&runs=r1,r3");
    expect(await screen.findByRole("heading", { level: 2, name: "Final values" })).toBeInTheDocument();
  });

  it("filters the list of runs while you type and removes a run with its chip", async () => {
    mockApi({ "/api/runs": ROWS, "/api/compare?runs=r1": compareView() });
    renderAt("/compare?runs=r1");
    const list = await screen.findByRole("list", { name: "Runs of the dataset" });
    await userEvent.type(screen.getByRole("searchbox", { name: "Search runs" }), "swin");
    expect(within(list).getAllByRole("checkbox")).toHaveLength(1);
    await userEvent.click(screen.getByRole("button", { name: /^Remove ViT-B\/16/ }));
    expect(screen.getByTestId("where").textContent).toBe("/compare?dataset=panda&runs=");
  });

  it("changes the dataset with its card, which says how many runs it has", async () => {
    mockApi({ "/api/runs": ROWS, "/api/compare?runs=r1%2Cr2%2Cr3": compareView(), "/api/compare/speedup?runs=r1%2Cr2%2Cr3": speedupView() });
    renderAt("/compare?runs=r1,r2,r3");
    const cards = await screen.findByRole("list", { name: "Dataset" });
    expect(within(cards).getByRole("button", { name: /^PANDA\s*3 runs$/ })).toHaveAttribute("aria-pressed", "true");
    const other = within(cards).getAllByRole("button").find((b) => b.getAttribute("aria-pressed") === "false")!;
    await userEvent.click(other);
    expect(screen.getByTestId("where").textContent).not.toContain("dataset=panda");
    expect(other).toHaveAttribute("aria-pressed", "true");
  });

  it("drops runs of another dataset from the URL", async () => {
    mockApi({ "/api/runs": ROWS, "/api/compare?runs=r1%2Cr3": compareView(), "/api/compare/speedup?runs=r1%2Cr3": speedupView() });
    renderAt("/compare?runs=r1,m1,r3");
    await screen.findByRole("heading", { level: 2, name: "Final values" });
    await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/compare?dataset=panda&runs=r1,r3"));
  });

  it("lists only what differs and counts the rest, which can be shown", async () => {
    mockApi({ "/api/runs": ROWS, [COMPARE]: compareView(), [SPEEDUP]: speedupView() });
    renderAt("/compare?runs=r1,r2,r3");
    const section = (await screen.findByRole("heading", { level: 2, name: "What changed" })).closest("section")!;
    const diff = within(section);
    expect(diff.getByText("data.image_size")).toBeInTheDocument();
    expect(diff.getByText("Commit")).toBeInTheDocument();
    expect(diff.queryByText("training.lr")).not.toBeInTheDocument();
    expect(diff.getAllByText("default").length).toBe(1);
    expect(diff.queryByText("training.lr")).not.toBeInTheDocument();
    await userEvent.click(diff.getByRole("checkbox", { name: "2 settings are the same, show them" }));
    expect(diff.getByText("training.lr")).toBeInTheDocument();
    // paths and what only one run recorded are folded apart, not counted as the same
    const paths = diff.getByText("Paths (machine-dependent)", { selector: "summary" }).closest("details")!;
    expect(paths).not.toHaveAttribute("open");
    expect(within(paths).getByText("checkpoint.dir")).toBeInTheDocument();
    const single = diff.getByText("Recorded by only one run (1)", { selector: "summary" }).closest("details")!;
    expect(within(single).getByText("uncommitted changes")).toBeInTheDocument();
    expect(within(single).getAllByText("not recorded").length).toBe(2);
  });

  it("leaves out the changes section when the runs recorded nothing", async () => {
    const empty = { config: [], environment: [], config_same: [], environment_same: [], config_single: [], environment_single: [], paths: [] };
    mockApi({ "/api/runs": ROWS, [COMPARE]: compareView({ diff: empty }), [SPEEDUP]: speedupView() });
    renderAt("/compare?runs=r1,r2,r3");
    await screen.findByRole("heading", { level: 2, name: "Final values" });
    expect(screen.queryByRole("heading", { level: 2, name: "What changed" })).not.toBeInTheDocument();
  });

  it("says why when the API refuses the selection", async () => {
    mockApi({ "/api/runs": ROWS });
    renderAt("/compare?runs=r1,r2");
    expect(await screen.findByText(/Could not compare these runs: Run not found/)).toBeInTheDocument();
  });

  it("leaves out the sections the runs have no data for", async () => {
    mockApi({
      "/api/runs": ROWS,
      "/api/compare?runs=r1%2Cr3": compareView({ energy: [], perclass: null, headline: null }),
      "/api/compare/speedup?runs=r1%2Cr3": speedupView({ available: false, reason: "Speedup needs two selected runs with epoch timing." }),
    });
    renderAt("/compare?runs=r1,r3");
    await screen.findByRole("heading", { level: 2, name: "Final values" });
    expect(screen.queryByRole("heading", { level: 2, name: "Energy" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { level: 2, name: "Class by class" })).not.toBeInTheDocument();
    expect(await screen.findByText("Speedup needs two selected runs with epoch timing.")).toBeInTheDocument();
  });
});

describe("Runs page selection", () => {
  it("compares the ticked runs and keeps to one dataset", async () => {
    mockApi({ "/api/runs": ROWS, [COMPARE]: compareView(), [SPEEDUP]: speedupView() });
    renderAt("/runs");
    const compare = await screen.findByRole("button", { name: "Compare" });
    expect(compare).toBeDisabled();
    await userEvent.click(screen.getByRole("checkbox", { name: /Select Swin-T to compare/ }));
    expect(screen.getByText("1 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: /Select ViT-Ti\/16 to compare/ })).toBeDisabled(); // another dataset
    await userEvent.click(screen.getAllByRole("checkbox", { name: /Select ViT-B\/16 to compare/ })[0]!);
    expect(compare).toBeEnabled();
    await userEvent.click(compare);
    expect(screen.getByTestId("where").textContent).toMatch(/^\/compare\?(dataset=panda&)?runs=/);
    expect(await screen.findByRole("heading", { level: 1, name: "Compare" })).toBeInTheDocument();
  });

  it("has Compare in the side bar", async () => {
    mockApi({ "/api/runs": ROWS });
    renderAt("/runs");
    const nav = await screen.findByRole("navigation", { name: "Main" });
    expect(within(nav).getByRole("link", { name: "Compare" })).toHaveAttribute("href", "/compare");
    expect(within(nav).getAllByRole("link").map((a) => a.textContent)).toEqual(["Runs", "Active", "Compare", "Launch", "Predictor", "Dataset", "Models", "Disk space"]);
  });
});

describe("Saved comparisons", () => {
  const SAVED = { id: "a".repeat(32), name: "The two backbones", search: "?dataset=panda&runs=r1,r2,r3", created: "2026-12-23T10:00:00" };
  const list = (...items: (typeof SAVED)[]) => ({ items, problem: null, detail: "" });
  const OPTIONS = { read_only: false, write_locked: false };
  const BASE = { "/api/runs": ROWS, [COMPARE]: compareView(), [SPEEDUP]: speedupView(), "/api/launch/options": OPTIONS };

  /** A server that keeps the saved comparisons; returns what was written. */
  function server(routes: Record<string, unknown>, items: (typeof SAVED)[]) {
    const writes: { method: string; url: string; body: unknown }[] = [];
    let kept = items;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method ?? "GET";
        if (method !== "GET") {
          const body = init?.body ? (JSON.parse(init.body as string) as typeof SAVED) : null;
          writes.push({ method, url, body });
          if (method === "DELETE") kept = kept.filter((c) => !url.split("?")[0]!.endsWith(c.id));
          else if (url === "/api/comparisons") kept = [{ ...SAVED, ...body!, id: "b".repeat(32) }, ...kept];
          else kept = kept.map((c) => (url.endsWith(c.id) ? { ...c, name: body!.name } : c));
          return new Response(JSON.stringify(method === "DELETE" ? list(...kept) : kept[0]), { status: 200 });
        }
        if (url === "/api/comparisons") return new Response(JSON.stringify(list(...kept)), { status: 200 });
        if (url in routes) return new Response(JSON.stringify(routes[url]), { status: 200 });
        return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      }),
    );
    return writes;
  }

  it("saves the selection on screen under a name", async () => {
    const writes = server(BASE, []);
    renderAt("/compare?runs=r1,r2,r3");
    const save = await screen.findByRole("button", { name: "Save comparison" });
    await waitFor(() => expect(save).toBeEnabled());
    await userEvent.click(save);
    await userEvent.type(screen.getByRole("textbox", { name: "Name of the comparison" }), "Mine");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByRole("link", { name: "Mine" })).toHaveAttribute("aria-current", "page");
    expect(writes).toEqual([{ method: "POST", url: "/api/comparisons", body: { name: "Mine", search: "?dataset=panda&runs=r1,r2,r3" } }]);
  });

  it("opens a saved one, renames it and deletes it after asking", async () => {
    const writes = server(BASE, [SAVED]);
    renderAt("/compare?dataset=medmnist_breast&runs=m1");
    await userEvent.click(await screen.findByText("Saved comparisons (1)"));
    await userEvent.click(screen.getByRole("link", { name: SAVED.name }));
    expect(screen.getByTestId("where").textContent).toBe(`/compare${SAVED.search}`);

    const rename = screen.getByRole("button", { name: `Rename ${SAVED.name}` });
    await waitFor(() => expect(rename).toBeEnabled());
    await userEvent.click(rename);
    const field = screen.getByRole("textbox", { name: "Name of the comparison" });
    await userEvent.clear(field);
    await userEvent.type(field, "Backbones");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByRole("link", { name: "Backbones" })).toBeInTheDocument();
    expect(writes[0]!.body).toEqual({ name: "Backbones", seen: SAVED.name });

    await userEvent.click(screen.getByRole("button", { name: "Delete Backbones" }));
    expect(writes).toHaveLength(1);
    const ask = screen.getByRole("dialog", { name: "Delete the saved comparison Backbones?" });
    await userEvent.click(within(ask).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(screen.queryByRole("link", { name: "Backbones" })).not.toBeInTheDocument());
    expect(writes[1]).toEqual({ method: "DELETE", url: `/api/comparisons/${SAVED.id}?seen=Backbones`, body: null });
  });

  it("says which runs of a link are gone", async () => {
    server(BASE, []);
    renderAt("/compare?dataset=panda&runs=r1,gone1,r2,r3,gone2");
    expect(await screen.findByText(/Runs of this link that are not found with that identifier: gone1, gone2\./)).toHaveAttribute("role", "status");
    await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/compare?dataset=panda&runs=r1,r2,r3"));
    // It stays once the address no longer names them.
    expect(screen.getByText(/not found with that identifier: gone1, gone2/)).toBeInTheDocument();
  });

  it("does not delete one renamed in another tab without showing its name first", async () => {
    const asked: string[] = [];
    let name = SAVED.name;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (init?.method === "DELETE") {
          asked.push(new URL(url, "http://x").searchParams.get("seen")!);
          if (asked.at(-1) !== name) return new Response(JSON.stringify({ detail: "Changed elsewhere." }), { status: 412 });
          return new Response(JSON.stringify(list()), { status: 200 });
        }
        if (url === "/api/comparisons") return new Response(JSON.stringify(list({ ...SAVED, name })), { status: 200 });
        return new Response(JSON.stringify((BASE as Record<string, unknown>)[url] ?? {}), { status: url in BASE ? 200 : 404 });
      }),
    );
    renderAt("/compare?runs=r1,r2,r3");
    await userEvent.click(await screen.findByText("Saved comparisons (1)"));
    const remove = screen.getByRole("button", { name: `Delete ${SAVED.name}` });
    await waitFor(() => expect(remove).toBeEnabled());
    await userEvent.click(remove);
    name = "Renamed elsewhere";
    await userEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Delete" }));
    const again = await screen.findByRole("dialog", { name: "Delete the saved comparison Renamed elsewhere?" });
    expect(within(again).getByRole("alert")).toHaveTextContent("Changed elsewhere.");
    await userEvent.click(within(again).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(asked).toEqual([SAVED.name, "Renamed elsewhere"]);
  });

  it("forgets the missing runs once the selection is another one, also if it comes back", async () => {
    server({ ...BASE, "/api/compare?runs=r1%2Cr2": compareView(), "/api/compare/speedup?runs=r1%2Cr2": speedupView() }, []);
    renderAt("/compare?dataset=panda&runs=r1,gone1,r2,r3");
    expect(await screen.findByText(/with that identifier: gone1\./)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /Remove Swin-T/ }));
    await waitFor(() => expect(screen.queryByText(/gone1/)).not.toBeInTheDocument());
    await userEvent.click(screen.getByRole("button", { name: "Change runs" }));
    await userEvent.click(screen.getByRole("checkbox", { name: /Swin-T/ }));
    expect(screen.getByTestId("where").textContent).toBe("/compare?dataset=panda&runs=r1,r2,r3");
    expect(screen.queryByText(/gone1/)).not.toBeInTheDocument();
  });

  it("finds a run whose identifier gained or lost the suffix of a copy, if only one can be it", async () => {
    const rows = [...ROWS.slice(1), { ...ROWS[0]!, id: "r1-ab12" }, { ...ROWS[2]!, id: "t1-aaaa" }, { ...ROWS[2]!, id: "t1-bbbb" }];
    server({ ...BASE, "/api/runs": rows }, []);
    renderAt("/compare?dataset=panda&runs=r1,r2-cd34,r3,t1&ref=r1");
    expect(await screen.findByText(/with that identifier: t1\./)).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/compare?dataset=panda&runs=r1-ab12,r2,r3&ref=r1-ab12"));
  });

  it("in read-only mode shows them with the buttons disabled and the reason", async () => {
    server({ ...BASE, "/api/launch/options": { read_only: true, write_locked: false } }, [SAVED]);
    renderAt("/compare?runs=r1,r2,r3");
    expect(await screen.findByText("The web is in read-only mode.")).toBeInTheDocument();
    await userEvent.click(await screen.findByText("Saved comparisons (1)"));
    for (const name of ["Save comparison", `Rename ${SAVED.name}`, `Delete ${SAVED.name}`]) {
      expect(screen.getByRole("button", { name })).toBeDisabled();
    }
    expect(screen.getByRole("link", { name: SAVED.name })).toBeInTheDocument();
  });
});
