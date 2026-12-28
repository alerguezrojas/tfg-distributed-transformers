import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { LangProvider, setCurrentLang } from "../i18n";
import { ThemeProvider } from "../lib/theme";
import { chestAbsent, datasetRows, pandaView, worthMachine } from "../test/datasetFixtures";
import { runRow } from "../test/fixtures";

// ECharts needs a canvas, which jsdom does not have: the options are checked in datasets.test.ts.
vi.mock("../components/EChart", () => ({
  EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div>,
}));

const ROWS = [runRow({ id: "r1", dataset: "panda", model: "vit_base_patch16_224" }), runRow({ id: "m1", dataset: "medmnist_breast" })];
let urls: string[] = [];

function mockApi(routes: Record<string, unknown>) {
  urls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string) => {
      urls.push(input);
      const url = new URL(input, "http://localhost");
      const hit = routes[url.pathname];
      if (hit === undefined) return new Response(JSON.stringify({ detail: "Dataset not found" }), { status: 404 });
      return new Response(JSON.stringify(hit), { status: 200 });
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

const API = {
  "/api/runs": ROWS,
  "/api/datasets": datasetRows(),
  "/api/datasets/panda": pandaView(),
  "/api/datasets/medmnist_chest": chestAbsent(),
};

beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })));
afterEach(() => {
  vi.unstubAllGlobals();
  setCurrentLang("en");
});

describe("Datasets index", () => {
  it("finds a dataset by its name or its description, and keeps the search in the address", async () => {
    mockApi(API);
    renderAt("/datasets");
    const list = await screen.findByRole("list", { name: "Datasets" });
    await userEvent.type(screen.getByRole("searchbox", { name: "Search the datasets" }), "panda");
    expect(within(list).getAllByRole("heading", { level: 2 }).map((h) => h.textContent)).toEqual(["PANDA"]);
    expect(screen.getByTestId("where")).toHaveTextContent("/datasets?q=panda");
    await userEvent.type(screen.getByRole("searchbox", { name: "Search the datasets" }), "zz");
    expect(screen.getByText('No dataset matches "pandazz".')).toBeInTheDocument();
  });

  it("has a line per dataset, also the ones with no runs or not on this machine", async () => {
    mockApi(API);
    renderAt("/datasets");
    const list = await screen.findByRole("list", { name: "Datasets" });
    const cards = within(list).getAllByRole("listitem", { name: "" }).filter((li) => li.querySelector("h2"));
    expect(cards.map((c) => c.querySelector("h2")?.textContent)).toEqual(["BigEarthNet", "ChestMNIST", "PANDA", "SICAPv2"]);
    const panda = cards[2]!;
    expect(within(panda).getByText("10,616 prostate biopsies graded in 6 ISUP grades")).toBeInTheDocument();
    expect(within(panda).getByText("7,433 training, 1,593 validation, 1,590 test")).toBeInTheDocument();
    expect(within(panda).getByText("Multiclass, ordered classes, 6 classes")).toBeInTheDocument();
    expect(within(panda).queryByText("Not on this machine")).toBeNull();
    expect(within(panda).getByText("Best: 0.862 QWK")).toBeInTheDocument();
    expect(within(panda).getByRole("link", { name: "ViT-B/16, best of 111 runs" })).toHaveAttribute("href", "/runs/29112026_164316");
    expect(within(panda).getByRole("link", { name: "PANDA" })).toHaveAttribute("href", "/datasets/panda");
  });

  it("says plainly what a dataset without data or runs lacks", async () => {
    mockApi(API);
    renderAt("/datasets");
    await screen.findByRole("heading", { name: "ChestMNIST" });
    const chest = screen.getByRole("heading", { name: "ChestMNIST" }).closest("li")!;
    expect(within(chest).getByText("Not on this machine")).toBeInTheDocument();
    expect(within(chest).getByText("No runs yet")).toBeInTheDocument();
    const sicap = screen.getByRole("heading", { name: "SICAPv2" }).closest("li")!;
    expect(within(sicap).getByText("External validation")).toBeInTheDocument();
    expect(within(sicap).getByText("155 test")).toBeInTheDocument();
  });

  it("is in the top bar and opens a dataset", async () => {
    mockApi(API);
    renderAt("/runs");
    await userEvent.click(screen.getByRole("link", { name: "Dataset" }));
    await userEvent.click(await screen.findByRole("link", { name: "PANDA" }));
    expect(await screen.findByRole("heading", { level: 1, name: "PANDA" })).toBeInTheDocument();
    expect(screen.getByTestId("where")).toHaveTextContent("/datasets/panda");
  });

  it("shows the error when the list cannot be read", async () => {
    mockApi({});
    renderAt("/datasets");
    expect(await screen.findByText(/Could not load the datasets/)).toBeInTheDocument();
  });

  it("is in Spanish with the selector", async () => {
    mockApi(API);
    setCurrentLang("es");
    renderAt("/datasets");
    expect((await screen.findAllByText("Aún sin runs")).length).toBeGreaterThan(0);
    expect(screen.getByText("No está en esta máquina")).toBeInTheDocument();
    expect(screen.getAllByText(/^Multiclase, clases ordenadas/).length).toBeGreaterThan(0);
  });
});

describe("Dataset page", () => {
  it("opens with the headline, the sizes and where they come from", async () => {
    mockApi(API);
    renderAt("/datasets/panda");
    expect(await screen.findByRole("heading", { level: 1, name: "PANDA" })).toBeInTheDocument();
    expect(screen.getByText("10,616 prostate biopsies graded in 6 ISUP grades")).toBeInTheDocument();
    const sizes = screen.getByRole("region", { name: "Size of the dataset" });
    expect(within(sizes).getByText("7,433")).toBeInTheDocument();
    expect(within(sizes).getByText("Validation")).toBeInTheDocument();
    expect(within(sizes).getAllByText("counted on this machine")).toHaveLength(3);
    expect(screen.getByText(/Ordered from lowest to highest: ISUP 0, ISUP 1/)).toBeInTheDocument();
  });

  it("says where the class figures come from before the chart, and reads the imbalance", async () => {
    mockApi(API);
    renderAt("/datasets/panda");
    const source = await screen.findByRole("note", { name: "Where the figures come from" });
    expect(within(source).getByText("Counted here")).toBeInTheDocument();
    expect(within(source).getByText("Counted on the files of this machine (train.csv, splits.csv).")).toBeInTheDocument();
    expect(screen.getByText("The largest class, ISUP 0 (2,025), has 2.4 times the samples of the smallest, ISUP 5 (857).")).toBeInTheDocument();
    expect(screen.getByTestId("chart")).toHaveTextContent("Bar chart of the samples per class in the training split");
    const kpi = screen.getByRole("region", { name: "Reading of the split" });
    expect(within(kpi).getByText("2.4x")).toBeInTheDocument();
    expect(within(kpi).getByText("Karolinska 3,821, Radboud 3,612")).toBeInTheDocument();
    // the values behind the chart are a click away, as on every chart
    expect(screen.getAllByText("Show as a table").length).toBeGreaterThan(0);
  });

  it("says how many test samples are also in train, and nothing where it was not searched", async () => {
    mockApi(API);
    const { unmount } = renderAt("/datasets/panda");
    const table = await screen.findByRole("table", { name: "Copies between splits" });
    expect(within(table).getByRole("row", { name: "Test 1,590 156 87" })).toBeInTheDocument();
    expect(within(table).getByRole("row", { name: "Training 7,433 650 –" })).toBeInTheDocument();
    expect(screen.getByText(/At least 5.5% of test/)).toBeInTheDocument();
    expect(screen.getByText(/Groups of copies with different labels: 3 of 465/)).toBeInTheDocument();
    unmount();
    renderAt("/datasets/medmnist_chest");
    await screen.findByRole("heading", { level: 1 });
    expect(screen.queryByText("Copies between splits")).toBeNull();
  });

  it("changes the split and keeps it in the address", async () => {
    mockApi(API);
    renderAt("/datasets/panda");
    await screen.findByRole("note", { name: "Where the figures come from" });
    await userEvent.click(screen.getByRole("button", { name: "Validation" }));
    expect(screen.getByTestId("where")).toHaveTextContent("/datasets/panda?split=val");
    expect(screen.getByTestId("chart")).toHaveTextContent("validation split");
    expect(screen.getByText(/ISUP 0 \(434\)/)).toBeInTheDocument();
  });

  it("has one picture per class served by the image route, and the note of a mosaic", async () => {
    mockApi(API);
    renderAt("/datasets/panda");
    await screen.findByRole("heading", { name: "Examples" });
    const imgs = screen.getAllByRole("img", { name: /^Example of ISUP/ });
    expect(imgs).toHaveLength(6);
    expect(imgs[2]).toHaveAttribute("src", "/api/datasets/panda/classes/2/image");
    expect(screen.getByText("radboud, Gleason 3+4")).toBeInTheDocument();
    expect(screen.getByText("One mosaic per grade.")).toBeInTheDocument();
  });

  it("lists the best runs with the filtered table and Compare one click away", async () => {
    mockApi(API);
    renderAt("/datasets/panda");
    const section = (await screen.findByRole("heading", { name: "Best runs" })).closest("section")!;
    expect(within(section).getByText(/Ranked by QWK, the main metric of this dataset: the best validation value of each run, whichever metric it chose its best epoch with\. 111 of 113 runs compete\./)).toBeInTheDocument();
    expect(within(section).getByText("2 finished runs did not record QWK and are left out.")).toBeInTheDocument();
    const table = within(section).getByRole("table", { name: "Best runs of PANDA" });
    expect(within(table).getByText("0.862")).toBeInTheDocument();
    expect(within(table).getByRole("link", { name: "ViT-B/16" })).toHaveAttribute("href", "/runs/29112026_164316");
    expect(within(section).getByRole("link", { name: "Compare runs of PANDA" })).toHaveAttribute("href", "/compare?dataset=panda");
    expect(within(section).getByRole("link", { name: "All 113 runs in the table" })).toHaveAttribute("href", "/runs?dataset=panda");
  });

  it("says which run is worth its time, one machine at a time", async () => {
    const view = pandaView();
    view.runs.worth = [worthMachine(), worthMachine({ env: "kaggle", enough: null })];
    mockApi({ ...API, "/api/datasets/panda": view });
    renderAt("/datasets/panda");
    const card = (await screen.findByRole("heading", { name: "Which run is worth its time" })).closest("div.flex-col")! as HTMLElement;
    expect(within(card).getByText(/gets to 0\.855 in 1 h 40 min\. Within 0\.02 of it there is ViT-S\/16/)).toBeInTheDocument();
    expect(within(card).getByTestId("chart")).toHaveTextContent("QWK of each run against how long it took, on verode");
    await userEvent.click(within(card).getByRole("button", { name: "kaggle" }));
    expect(within(card).getByText(/None that takes clearly less/)).toBeInTheDocument();
    expect(within(card).getByTestId("chart")).toHaveTextContent("on kaggle");
  });

  it("shows the fact sheet with the licence and the link to the source", async () => {
    mockApi(API);
    renderAt("/datasets/panda");
    const sheet = (await screen.findByRole("heading", { name: "Fact sheet" })).closest("section")!;
    expect(within(sheet).getByText("Quadratic weighted kappa")).toBeInTheDocument();
    expect(within(sheet).getByText("Radboud, Karolinska")).toBeInTheDocument();
    expect(within(sheet).getByText("CC BY-NC-SA 4.0")).toBeInTheDocument();
    expect(within(sheet).getByRole("link", { name: /Original source/ })).toHaveAttribute("href", "https://doi.org/10.1038/s41591-021-01620-2");
  });

  it("without the data, says what is needed instead of the pictures and has no figures to chart", async () => {
    mockApi(API);
    renderAt("/datasets/medmnist_chest");
    expect(await screen.findByRole("heading", { level: 1, name: "ChestMNIST" })).toBeInTheDocument();
    expect(screen.getByText("Not on this machine")).toBeInTheDocument();
    expect(screen.getAllByText(/data_roots\.medmnist/).length).toBeGreaterThan(0);
    expect(screen.queryAllByRole("img", { name: /^Example of/ })).toHaveLength(0);
    expect(screen.queryByTestId("chart")).not.toBeInTheDocument();
    expect(screen.getAllByText(/No figures: the data is not on this machine/)).toHaveLength(1);
    expect(screen.getByText("No run of this dataset in logs/ yet.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Launch one" })).toHaveAttribute("href", "/launch");
    expect(screen.getAllByText("documented figure, not counted here")).toHaveLength(3);
  });

  it("says when the figures are only approximate reference ones and when a run gave them", async () => {
    const base = pandaView();
    mockApi({
      ...API,
      "/api/datasets/panda": pandaView({ distribution: { ...base.distribution, source: "reference", approximate: true, source_text: "Approximate figures included with the project." } }),
    });
    const first = renderAt("/datasets/panda");
    const note = await screen.findByRole("note", { name: "Where the figures come from" });
    expect(within(note).getByText("Reference figures")).toBeInTheDocument();
    expect(within(note).getByText("Approximate figures included with the project.")).toBeInTheDocument();
    first.unmount();
    vi.unstubAllGlobals();
    mockApi({
      ...API,
      "/api/datasets/panda": pandaView({ distribution: { ...base.distribution, source: "run", run_id: "17102026_163312", source_text: "Measured on the validation set from the monitor of run 17102026_163312." } }),
    });
    renderAt("/datasets/panda");
    const runNote = await screen.findByRole("note", { name: "Where the figures come from" });
    expect(within(runNote).getByRole("link", { name: "Open the run" })).toHaveAttribute("href", "/runs/17102026_163312");
  });

  it("says so for a dataset that does not exist and does not retry", async () => {
    mockApi(API);
    renderAt("/datasets/nope");
    expect(await screen.findByText("There is no dataset called nope.")).toBeInTheDocument();
    expect(urls.filter((u) => u === "/api/datasets/nope")).toHaveLength(1);
  });

  it("is in Spanish: source, readings and sizes", async () => {
    setCurrentLang("es");
    const view = pandaView();
    mockApi({ ...API, "/api/datasets/panda": { ...view, headline: "10 616 biopsias de próstata graduadas en 6 grados ISUP" } });
    renderAt("/datasets/panda");
    expect(await screen.findByText("10 616 biopsias de próstata graduadas en 6 grados ISUP")).toBeInTheDocument();
    expect(screen.getByRole("note", { name: "De dónde salen las cifras" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Entrenamiento" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Mejores runs" })).toBeInTheDocument();
    expect(screen.getAllByText("7 433").length).toBeGreaterThan(0);
  });
});

describe("Runs filtered by dataset", () => {
  it("opens the table with the dataset of the link already chosen", async () => {
    mockApi({ "/api/runs": [runRow({ id: "r1", dataset: "panda", title: "vit_base, AMP (29 Nov 10:00)" }), runRow({ id: "m1", dataset: "medmnist_breast" })] });
    renderAt("/runs?dataset=panda");
    await screen.findByRole("table");
    expect(screen.getByRole("combobox", { name: "Dataset" })).toHaveValue("panda");
    expect(screen.getByText("1 of 2 runs")).toBeInTheDocument();
  });
});

describe("palette", () => {
  it("finds the Dataset page and each dataset by name", async () => {
    mockApi(API);
    renderAt("/runs");
    await userEvent.keyboard("{Control>}k{/Control}");
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("option", { name: /^Dataset/ })).toBeInTheDocument();
    expect(within(dialog).queryByRole("option", { name: /ChestMNIST/ })).not.toBeInTheDocument();     // not without a query
    await userEvent.type(within(dialog).getByRole("combobox"), "chest");
    await waitFor(() => expect(within(dialog).getByRole("option", { name: /ChestMNIST/ })).toBeInTheDocument());
    await userEvent.click(within(dialog).getByRole("option", { name: /ChestMNIST/ }));
    await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent("/datasets/medmnist_chest"));
  });

  it("a dataset brought from Hugging Face says where it comes from and what to know of it", async () => {
    const origin = { id: "ana/flowers", column: "label", config: "configs/hf_ana_flowers.local.yaml", downloaded: "24/12/2026", revision: "0123456789abcdef", url: "https://huggingface.co/datasets/ana/flowers", notes: ["40 of the 100 images of test are also in train."] };
    mockApi({ "/api/runs": [], "/api/datasets": datasetRows(), "/api/datasets/hf_ana_flowers": pandaView({ name: "hf_ana_flowers", ordinal: false, origin }) });
    renderAt("/datasets/hf_ana_flowers");
    expect(await screen.findByRole("heading", { name: "Brought from Hugging Face" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^ana\/flowers/ })).toHaveAttribute("href", origin.url);
    expect(screen.getByText(/Downloaded on 24\/12\/2026, revision 0123456/)).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "What to know before believing its metrics" })).getAllByRole("listitem")).toHaveLength(1);
  });
});
