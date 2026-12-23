import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../../App";
import { LangProvider, setCurrentLang } from "../../i18n";
import { ThemeProvider } from "../../lib/theme";
import { datasetRows } from "../../test/datasetFixtures";
import { absent, dataset, exploreDatasets, exploreModels, network } from "../../test/exploreFixtures";
import { launchOptions } from "../../test/launchFixtures";
import { catalog } from "../../test/modelFixtures";

vi.mock("../EChart", () => ({
  EChart: ({ label, onPick }: { label: string; onPick?: (name: string) => void }) => (
    <button type="button" onClick={() => onPick?.("resnet18.a1_in1k")}>
      {label}
    </button>
  ),
}));

let sent: { url: string; init: RequestInit }[] = [];

/** ``routes``: path -> answer, or a function of the search. */
function mockApi(routes: Record<string, unknown>) {
  sent = [];
  const all: Record<string, unknown> = { "/api/runs": [], "/api/datasets": datasetRows(), "/api/models": catalog(), "/api/launch/options": launchOptions(), ...routes };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input, "http://localhost");
      if (init?.method === "POST") sent.push({ url: url.pathname, init });
      const hit = all[url.pathname];
      if (hit instanceof Response) return hit.clone();
      if (hit === undefined) return new Response(JSON.stringify({ detail: "nothing here" }), { status: 404 });
      return new Response(JSON.stringify(typeof hit === "function" ? hit(url.searchParams) : hit), { status: 200 });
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
        <LangProvider>
          <MemoryRouter initialEntries={[path]}>
            <AppRoutes />
            <Where />
          </MemoryRouter>
        </LangProvider>
      </Providers>
    </ThemeProvider>,
  );
}

beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })));
afterEach(() => {
  vi.unstubAllGlobals();
  setCurrentLang("en");
});

describe("Explore datasets", () => {
  it("is one tab away from the project's own and leaves the search behind", async () => {
    mockApi({ "/api/explore/datasets": exploreDatasets() });
    renderAt("/datasets?q=panda");
    await userEvent.click(await screen.findByRole("button", { name: "Explore" }));
    expect(screen.getByTestId("where")).toHaveTextContent("/datasets?view=explore");
    expect(within(await screen.findByRole("list", { name: "Quick to train" })).getByRole("heading", { name: "BloodMNIST" })).toBeInTheDocument();
  });

  it("downloads, shows how it goes and then offers to train", async () => {
    let state = absent();
    mockApi({
      "/api/explore/datasets": () => exploreDatasets([dataset({ download: state })]),
      "/api/downloads": () => (state = { ...absent(), state: "running", job_id: "j1", done: 17_730_927 }),
      "/api/downloads/j1/stop": () => (state = { ...absent(), state: "here" }),
    });
    renderAt("/datasets?view=explore");
    await userEvent.click(await screen.findByRole("button", { name: "Download BloodMNIST" }));
    expect(await screen.findByRole("progressbar", { name: "Download of BloodMNIST" })).toHaveAttribute("aria-valuenow", "50");
    expect(sent[0]?.init.body).toBe(JSON.stringify({ kind: "dataset", name: "medmnist_blood" }));
    expect(new Headers(sent[0]?.init.headers).get("X-Paravit-Action")).toBe("download");
    await userEvent.click(screen.getByRole("button", { name: "Stop the download of BloodMNIST" }));
    expect(await screen.findByRole("link", { name: "Train with BloodMNIST" })).toHaveAttribute("href", "/launch?config=configs%2Fmedmnist_blood_local.yaml");
  });

  it("says why a download failed or was refused", async () => {
    mockApi({
      "/api/explore/datasets": exploreDatasets([dataset({ download: { ...absent(), state: "failed", error: "no network" } })]),
      "/api/downloads": new Response(JSON.stringify({ detail: "It cannot be downloaded: no space" }), { status: 422 }),
    });
    renderAt("/datasets?view=explore");
    expect(await screen.findByRole("alert")).toHaveTextContent("no network");
    await userEvent.click(await screen.findByRole("button", { name: "Download BloodMNIST" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("no space"));
  });

  it("can be looked at, without buttons, in read-only mode", async () => {
    mockApi({ "/api/explore/datasets": exploreDatasets(), "/api/launch/options": launchOptions({ read_only: true }) });
    renderAt("/datasets?view=explore");
    expect(await screen.findByText(/read-only mode/)).toBeInTheDocument();
    expect(await screen.findByText("35 MB")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Download/ })).not.toBeInTheDocument();
  });

  it("keeps what nobody has used yet out of the project's list", async () => {
    const [first, ...rest] = datasetRows();
    mockApi({ "/api/datasets": [{ ...first!, name: "medmnist_tissue", downloadable: true, present: false, n_runs: 0, best: null }, ...rest] });
    renderAt("/datasets");
    await screen.findByRole("list", { name: "Datasets" });
    expect(screen.queryByText("TissueMNIST")).not.toBeInTheDocument();
  });
});

describe("Explore models", () => {
  const found = (q: URLSearchParams) => {
    const names = Array.from({ length: 30 }, (_, k) => `resnet18.x${k}`);
    const at = Number(q.get("offset"));
    return { total: names.length, models: names.slice(at, at + Number(q.get("limit"))).map((name) => network({ name, checked: false })) };
  };

  it("shows shelves with their figures and searches all of timm from the map", async () => {
    mockApi({ "/api/explore/models": exploreModels(), "/api/explore/models/search": found });
    renderAt("/models?view=explore");
    const shelf = await screen.findByRole("list", { name: "Small and good" });
    expect(within(shelf).getByRole("heading", { name: "EdgeNeXt-Small" })).toBeInTheDocument();
    expect(within(shelf).getByText("81.1% at 256 px")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /networks against their millions/ }));
    expect(screen.getByTestId("where")).toHaveTextContent("q=resnet18.a1_in1k");
    const results = await screen.findByRole("list", { name: "Networks found" });
    expect(within(results).getAllByRole("listitem")).toHaveLength(24);
    expect(within(results).getAllByText("Not tried yet with this project.")).toHaveLength(24);
    await userEvent.click(screen.getByRole("button", { name: "Show more" }));
    await waitFor(() => expect(within(results).getAllByRole("listitem")).toHaveLength(30));
    expect(screen.queryByRole("button", { name: "Show more" })).not.toBeInTheDocument();
  });
});
