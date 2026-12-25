import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../../App";
import { LangProvider, setCurrentLang } from "../../i18n";
import { ThemeProvider } from "../../lib/theme";
import { datasetRows } from "../../test/datasetFixtures";
import { absent, dataset, exploreDatasets, exploreFamilies, exploreModels, network } from "../../test/exploreFixtures";
import { hubDataset, hubDetail, hubTraining } from "../../test/hubFixtures";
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

describe("Datasets of Hugging Face", () => {
  const asked = () => vi.mocked(fetch).mock.calls.map(([url]) => String(url)).filter((url) => url.includes("/hub/"));

  it("sends what is written only when asked to, and shows what it finds in two groups", async () => {
    mockApi({
      "/api/explore/datasets": exploreDatasets(),
      "/api/explore/hub/search": { text: "", datasets: [hubDataset(), hubDataset({ id: "bob/photos", classification: false, license: "", gated: true })] },
    });
    renderAt("/datasets?view=explore");
    await userEvent.type(await screen.findByRole("searchbox", { name: "Search datasets on Hugging Face" }), "blood");
    expect(await screen.findByRole("heading", { name: "BloodMNIST" })).toBeInTheDocument();
    expect(asked()).toEqual([]);
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    const filed = await screen.findByRole("list", { name: "For image classification" });
    expect(asked()).toEqual(["/api/explore/hub/search?q=blood"]);
    expect(within(filed).getByText("CC BY-NC 4.0, no commercial use")).toBeInTheDocument();
    expect(within(filed).getByText("1,000 to 10,000")).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "Others with images" })).getByText("It asks for an account")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "BloodMNIST" })).not.toBeInTheDocument();
  });

  it("asks for one picture before the rest, and says when there are none", async () => {
    mockApi({ "/api/explore/hub/search": { text: "", datasets: [hubDataset()] } });
    renderAt("/datasets?view=explore&hub=flowers");
    const card = await screen.findByRole("article");
    const pictures = () => [...card.querySelectorAll("img")];
    expect(pictures()).toHaveLength(1);
    fireEvent.load(pictures()[0]!);
    expect(pictures()).toHaveLength(4);
    fireEvent.error(pictures()[2]!);
    expect(pictures()).toHaveLength(3);
    fireEvent.error(pictures()[0]!);
    expect(within(card).getByText("No preview")).toBeInTheDocument();
  });

  it("a topic searches and a card opens the dataset; back returns to the search", async () => {
    mockApi({
      "/api/explore/datasets": exploreDatasets(),
      "/api/explore/hub/search": { text: "", datasets: [hubDataset()] },
      "/api/explore/hub/dataset": hubDetail(),
      "/api/explore/hub/samples": { spread: true, samples: [{ k: 0, labels: { label: "rose" } }, { k: 1, labels: { label: "tulip" } }] },
    });
    renderAt("/datasets?view=explore");
    await userEvent.click(await screen.findByRole("button", { name: "Flowers" }));
    await userEvent.click(await screen.findByRole("button", { name: "flowers" }));
    expect(await screen.findByText("Yes: images with their class")).toBeInTheDocument();
    expect(await screen.findByRole("img", { name: "tulip" })).toHaveAttribute("src", "/api/explore/hub/picture?dataset=ana%2Fflowers&k=1&spread=true");
    expect(within(screen.getByRole("list", { name: "Classes" })).getAllByRole("listitem").map((x) => x.textContent)).toEqual(["tulip900", "rose300"]);
    expect(screen.getByText("train 1,200, test 40")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Back to the search" }));
    expect(screen.getByTestId("where")).toHaveTextContent("/datasets?view=explore&q=flowers&hub=flowers");
  });

  it("lets the column with the class be chosen", async () => {
    const classes = [{ name: "f", count: 2 }, { name: "m", count: 1 }];
    mockApi({
      "/api/explore/hub/dataset": hubDetail({ fit: "choose", labels: [{ column: "dx", multi: false, declared: false, n_classes: 1, classes: [{ name: "nevus", count: 3 }] }, { column: "sex", multi: false, declared: false, n_classes: 2, classes }] }),
      "/api/explore/hub/samples": { spread: true, samples: [{ k: 0, labels: { dx: "nevus", sex: "f" } }] },
    });
    renderAt("/datasets?view=explore&ds=ana/flowers");
    expect(await screen.findByRole("img", { name: "nevus" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "sex" }));
    expect(screen.getByRole("img", { name: "f" })).toBeInTheDocument();
  });

  it("brings a dataset to this machine and then offers to train with it", async () => {
    let state = hubTraining().download;
    mockApi({
      "/api/explore/hub/dataset": hubDetail(),
      "/api/explore/hub/samples": { spread: true, samples: [] },
      "/api/explore/hub/training": () => hubTraining({ grouped_by: "patient", partial: true, download: state }),
      "/api/downloads": () => (state = { ...state, state: "here" }),
    });
    renderAt("/datasets?view=explore&ds=ana/flowers");
    expect(await screen.findByText("The network would learn “label”: 2 classes.")).toBeInTheDocument();
    expect(screen.getByText(/does not publish validation: a tenth of train/)).toBeInTheDocument();
    expect(screen.getByText(/keeps together the images with the same “patient”/)).toBeInTheDocument();
    expect(screen.getByText(/only prepares the first part/)).toBeInTheDocument();
    expect(asked().at(-1)).toBe("/api/explore/hub/training?dataset=ana%2Fflowers&column=label");
    await userEvent.click(screen.getByRole("button", { name: /^Download/ }));
    expect(JSON.parse(String(sent[0]?.init.body))).toEqual({ kind: "hub", name: "ana/flowers:label" });
    expect(await screen.findByRole("link", { name: /See its page/ })).toHaveAttribute("href", "/datasets/hf_ana_flowers");
    expect(screen.getByRole("link", { name: /^Train/ }).getAttribute("href")).toContain("configs%2Fhf_ana_flowers.local.yaml");
  });

  it("says why a dataset cannot be brought", async () => {
    mockApi({
      "/api/explore/hub/dataset": hubDetail(),
      "/api/explore/hub/samples": { spread: true, samples: [] },
      "/api/explore/hub/training": hubTraining({ name: "", why_not: "it takes 900 GB" }),
    });
    renderAt("/datasets?view=explore&ds=ana/flowers");
    expect(await screen.findByText("It cannot be brought to train with it: it takes 900 GB.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Download/ })).not.toBeInTheDocument();
  });

  it("says why a dataset cannot be looked at and when there is no connection", async () => {
    mockApi({ "/api/explore/hub/dataset": hubDetail({ fit: "gated", note: "Its author asks for an account.", split: "", splits: [], labels: [], bytes: null, width: null }) });
    const first = renderAt("/datasets?view=explore&ds=ana/flowers");
    expect(await screen.findByText("Its author asks for an account.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /See it on Hugging Face/ })).toHaveAttribute("href", "https://huggingface.co/datasets/ana/flowers");
    first.unmount();
    mockApi({ "/api/explore/hub/search": new Response(JSON.stringify({ detail: "Hugging Face cannot be reached" }), { status: 503 }) });
    renderAt("/datasets?view=explore&hub=flowers");
    expect(await screen.findByText("Hugging Face cannot be reached")).toBeInTheDocument();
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
    await userEvent.click(await screen.findByRole("button", { name: "Recommended" }));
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

  const names = () => within(screen.getByRole("list", { name: "Families of networks" })).getAllByRole("heading").map((x) => x.textContent);

  it("opens on the families, with their outline, and orders and filters them", async () => {
    mockApi({ "/api/explore/models/families": exploreFamilies() });
    renderAt("/models?view=explore");
    await screen.findByRole("heading", { name: "ViT" });
    expect(names()).toEqual(["ViT", "ResNet", "CoAtNet, MaxViT", "CrossViT"]);
    expect(screen.getByRole("img", { name: /14 blocks, 9 with attention; positions per side from 56 to 14; channels from 256 to 384/ })).toBeInTheDocument();
    expect(screen.getByText("Without a drawing: its shape does not fit in one")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Most accurate" }));
    expect(names()).toEqual(["ViT", "CoAtNet, MaxViT", "ResNet", "CrossViT"]);
    await userEvent.click(screen.getByRole("button", { name: "Mixed" }));
    expect(names()).toEqual(["CoAtNet, MaxViT"]);
    await userEvent.click(screen.getByRole("button", { name: "Without attention" }));
    expect(names()).toEqual(["ResNet"]);
  });

  it("a family shows its own networks, and going back returns to all of them", async () => {
    const asked: (string | null)[] = [];
    mockApi({
      "/api/explore/models/families": exploreFamilies(),
      "/api/explore/models/search": (q: URLSearchParams) => (asked.push(q.get("family")), { total: 1, models: [network()] }),
    });
    renderAt("/models?view=explore");
    await userEvent.click(await screen.findByRole("button", { name: "CoAtNet, MaxViT" }));
    expect(await screen.findByText(/9 of the 14 blocks have attention between positions/)).toBeInTheDocument();
    expect(within(await screen.findByRole("list", { name: "Networks found" })).getByRole("heading", { name: "EdgeNeXt-Small" })).toBeInTheDocument();
    expect(asked).toEqual(["maxxvit"]);
    await userEvent.click(screen.getByRole("button", { name: "All the families" }));
    expect(screen.getByTestId("where")).toHaveTextContent("/models?view=explore");
    expect(await screen.findByRole("list", { name: "Families of networks" })).toBeInTheDocument();
  });
});
