import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "./App";
import { caseSet, classReport, layerStudy, runAlerts, runDetail, runLayers, runRow } from "./test/fixtures";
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
    runRow({ id: "a", title: "resnet50 (1 Dec)", model: "resnet50", dataset: "panda", best_val: 0.7 }),
    runRow({ id: "b", title: "vit_tiny (2 Dec)", dataset: "medmnist_breast", best_val: 0.9 }),
  ];

  it("lists the runs with a link to each and filters them", async () => {
    mockApi({ "/api/runs": rows });
    renderAt("/");
    const link = await screen.findByRole("link", { name: "ResNet-50" });
    expect(link).toHaveAttribute("href", "/runs/a");
    expect(screen.getByRole("link", { name: "ViT-Ti/16" })).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText("Filter runs"), "resnet");
    expect(screen.queryByRole("link", { name: "ViT-Ti/16" })).not.toBeInTheDocument();
    expect(screen.getByText(/1 of 2 runs/)).toBeInTheDocument();
  });

  it("shows the first problem as a note with its level icon, and nothing when there is none", async () => {
    mockApi({
      "/api/runs": [
        runRow({ id: "a", title: "resnet50 (1 Dec)", model: "resnet50", note: "Validation loss diverged at epoch 4", note_level: "serious" }),
        runRow({ id: "b", title: "vit_tiny (2 Dec)", note: "Update/weight ratio out of range", note_level: "info" }),
        runRow({ id: "c", title: "vit_small (3 Dec)", model: "vit_small_patch16_224" }),
      ],
    });
    renderAt("/runs");
    const row = (await screen.findByRole("link", { name: "ResNet-50" })).closest("tr")!;
    expect(within(row).getByText("Validation loss diverged at epoch 4")).toHaveAttribute("class", expect.stringContaining("truncate"));
    expect(within(row).getByRole("img", { name: "Warning" })).toBeInTheDocument();
    const info = screen.getByRole("link", { name: "ViT-Ti/16" }).closest("tr")!;
    expect(within(info).getByRole("img", { name: "Note" })).toBeInTheDocument();
    const none = screen.getByRole("link", { name: "ViT-S/16" }).closest("tr")!;
    expect(within(none).queryByRole("img", { name: /Warning|Note/ })).not.toBeInTheDocument();
  });

  it("sorts by a column when its header is clicked", async () => {
    mockApi({ "/api/runs": rows });
    renderAt("/runs");
    await screen.findByRole("link", { name: "ResNet-50" });
    await userEvent.click(screen.getByRole("button", { name: "Best val" }));
    const first = () => within(screen.getAllByRole("row")[1]!).getAllByRole("link")[0];
    expect(first()).toHaveTextContent("ViT-Ti/16"); // descending: 0.9 first
    await userEvent.click(screen.getByRole("button", { name: /Best val/ }));
    expect(first()).toHaveTextContent("ResNet-50");
  });
});

describe("Run page", () => {
  it("shows the run bar, the verdict, the figures and the notes on the Overview", async () => {
    mockApi({ "/api/runs/01122026_100000": { ...runDetail(), has_layers: false } });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByRole("heading", { level: 1, name: "ViT-Ti/16 on BreastMNIST" })).toBeInTheDocument();
    expect(screen.getByText("Finished in 2 min. Best val AUC 0.915.")).toBeInTheDocument();
    // The bar: the readable name, what tells the run apart, its state and the two pages.
    expect(screen.getByText("AMP")).toBeInTheDocument();
    expect(screen.getByText("Finished")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Overview" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: "Inside the model" })).toHaveAttribute("href", "/runs/01122026_100000/inside");
    // No pages that do not exist yet.
    expect(screen.queryByRole("link", { name: /Evaluate/ })).not.toBeInTheDocument();
    // The learning cards: the main metric and Accuracy, each with its change since epoch 1. The duration
    // is in the facts line, not in the band, and there is no test figure while the run has none.
    const band = within(screen.getByRole("region", { name: "How it learned" }));
    expect(band.getByRole("heading", { name: "Validation AUC" })).toBeInTheDocument();
    expect(band.getByText("0.915")).toBeInTheDocument();
    expect(band.getByText("+0.315")).toBeInTheDocument();
    expect(band.getAllByText(/since epoch 1 \(0\.600\)/)[0]).toBeInTheDocument();
    expect(band.getByText("Accuracy")).toBeInTheDocument();
    expect(band.queryByText("2 min")).not.toBeInTheDocument();
    expect(screen.getByText("2 min")).toBeInTheDocument();
    expect(screen.queryByText(/^Test AUC/)).not.toBeInTheDocument();
    // Without the monitor's files the case and class sections do not appear.
    expect(screen.queryByRole("heading", { name: "Case by case" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /by (grade|class)$/ })).not.toBeInTheDocument();
    // The serious problem carries the warning icon; the informative one, the note icon.
    const level = (text: string) => within(screen.getByText(text).closest("li")!).getByRole("img");
    expect(level("Overfitting since epoch 2")).toHaveAttribute("aria-label", "Warning");
    expect(level("Update/weight ratio out of range at epoch 3")).toHaveAttribute("aria-label", "Note");
    // The two curves are in sight at once: the metric and the loss; and the settings.
    expect(screen.getAllByTestId("chart").map((c) => c.textContent)).toEqual([
      expect.stringContaining("Validation AUC by epoch"),
      expect.stringContaining("Training and validation loss by epoch"),
    ]);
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

  it("offers the AUC tab when it is not the main metric, and not when it is", async () => {
    const d = { ...runDetail(), has_layers: false };
    mockApi({ "/api/runs/01122026_100000": d });
    const first = renderAt("/runs/01122026_100000");
    await screen.findByRole("heading", { name: "Validation loss" });
    expect(screen.queryByRole("button", { name: "AUC" })).not.toBeInTheDocument();
    first.unmount();

    const series = { key: "val_f1", label: "F1", higher_is_better: true, values: [0.4, 0.6, 0.7] };
    mockApi({ "/api/runs/01122026_100000": { ...d, metric_name: "F1", val_metrics: [series, ...d.val_metrics] } });
    renderAt("/runs/01122026_100000");
    await userEvent.click(await screen.findByRole("button", { name: "AUC" }));
    expect(screen.getAllByTestId("chart")[0]).toHaveTextContent("Validation AUC by epoch");
    const figure = screen.getAllByText("0.915").filter((e) => e.tagName === "SPAN");
    expect(figure).toHaveLength(1);
    expect(figure[0]).toHaveTextContent("0.915at epoch 3");
  });

  it("shows the case viewer: the most doubtful mistake first, the layers, the bars and the grid", async () => {
    mockApi({
      "/api/runs/01122026_100000": { ...runDetail(), has_layers: false },
      "/api/runs/01122026_100000/cases": caseSet(),
    });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByRole("heading", { name: "Case by case" })).toBeInTheDocument();
    // Case 3 (index 2) is the failed one with the lowest top probability (0.55 against 0.9).
    const thumbs = within(screen.getByRole("group", { name: "Choose a validation case" })).getAllByRole("button");
    expect(thumbs).toHaveLength(4);
    expect(thumbs[2]).toHaveAttribute("aria-pressed", "true");
    expect(thumbs[2]).toHaveAccessibleName("Case 3: label ISUP 1, model ISUP 2");
    expect(thumbs[2]).toHaveTextContent("1 to 2");
    expect(thumbs[0]).toHaveTextContent("2");
    expect(screen.getByText("2 of 4 misgraded")).toBeInTheDocument();
    // The boxes: the label with its detail, and the model with the verdict of the case.
    expect(screen.getByText("Model, epoch 3")).toBeInTheDocument();
    expect(screen.getByText("One grade off")).toBeInTheDocument();
    expect(screen.getByText("Gleason 3+4")).toBeInTheDocument();
    expect(screen.getByText("Karolinska, validation split")).toBeInTheDocument();
    // The bars: whole percents.
    expect(screen.getByText("45%")).toBeInTheDocument();
    expect(screen.getByText("55%")).toBeInTheDocument();
    // The image is the Grad-CAM layer of that epoch, then the tissue after the switch.
    const img = () => screen.getByAltText(/^Validation case 3/);
    expect(img()).toHaveAttribute("src", "/api/runs/01122026_100000/cases/2/image?layer=cam&epoch=3");
    const layer = within(screen.getByRole("group", { name: "Image layer" }));
    expect(layer.getByRole("button", { name: "Where it looks" })).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(layer.getByRole("button", { name: "Image" }));
    expect(img()).toHaveAttribute("src", "/api/runs/01122026_100000/cases/2/image?layer=tissue");
    // Another case: it matches, with the extreme probabilities; a case without a map has no switch.
    await userEvent.click(thumbs[0]!);
    expect(screen.getByText("Matches the label")).toBeInTheDocument();
    expect(screen.getByText(">99%")).toBeInTheDocument();
    expect(screen.getByText("<1%")).toBeInTheDocument();
    await userEvent.click(thumbs[3]!);
    expect(screen.getByText("2 grades off")).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Image layer" })).not.toBeInTheDocument();
    // The dataset is here: no remark about thumbnails.
    expect(screen.queryByText(/thumbnail/)).not.toBeInTheDocument();
  });

  it("says when the images are the monitor's thumbnails, and words a non-ordered task plainly", async () => {
    mockApi({
      "/api/runs/01122026_100000": { ...runDetail(), has_layers: false },
      "/api/runs/01122026_100000/cases": caseSet({ ordinal: false, image_source: "thumbnail" }),
    });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByText(/small thumbnail, enlarged/)).toBeInTheDocument();
    expect(screen.getByText("2 of 4 misclassified")).toBeInTheDocument();
    expect(screen.getByText("Misclassified")).toBeInTheDocument();
  });

  it("shows the class cards and the confusion matrix with the sentences computed from them", async () => {
    mockApi({
      "/api/runs/01122026_100000": { ...runDetail(), has_layers: false },
      "/api/runs/01122026_100000/cases": caseSet(),
      "/api/runs/01122026_100000/classes": classReport(),
    });
    renderAt("/runs/01122026_100000");
    const title = await screen.findByRole("heading", { name: "Grade by grade" });
    const section = within(title.closest("section")!);
    // Nine mistakes in the matrix, eight of them to a neighbouring grade.
    expect(section.getByText(/89% of the mistakes are one grade off\./)).toBeInTheDocument();
    expect(section.getByText(/ISUP 1 \(0\.50\) has the lowest recall\./)).toBeInTheDocument();
    // An example for each grade the panel has (the first case of that label).
    const examples = await section.findAllByRole("img", { name: /^Validation example of/ });
    expect(examples).toHaveLength(3);
    expect(section.getByAltText("Validation example of ISUP 2, Gleason 4+3")).toHaveAttribute(
      "src",
      "/api/runs/01122026_100000/cases/0/image?layer=tissue",
    );
    expect(section.getAllByText(/10 in validation/)).toHaveLength(3);
    expect(section.getByText("Gleason 4+3")).toBeInTheDocument();
    // The matrix: the diagonal is bold and every cell has its tooltip.
    const table = within(section.getByRole("table"));
    expect(table.getByTitle("Label ISUP 1, predicted ISUP 0: 2 of 10 (20%)")).toHaveTextContent("2");
    expect(table.getByTitle("Label ISUP 1, predicted ISUP 1: 5 of 10 (50%)")).toHaveClass("font-semibold");
  });

  it("calls the section 'Class by class' and skips the nearby sentence when the classes are not ordered", async () => {
    mockApi({
      "/api/runs/01122026_100000": { ...runDetail(), has_layers: false },
      "/api/runs/01122026_100000/classes": classReport({ ordinal: false }),
    });
    renderAt("/runs/01122026_100000");
    expect(await screen.findByRole("heading", { name: "Class by class" })).toBeInTheDocument();
    expect(screen.queryByText(/one grade off/)).not.toBeInTheDocument();
    // Without the case panel the cards have no image.
    expect(screen.queryByRole("img", { name: /^Validation example/ })).not.toBeInTheDocument();
  });

  it("uses the ordered-class figures in the band when the report has them", async () => {
    mockApi({
      "/api/runs/01122026_100000": { ...runDetail(), has_layers: false },
      "/api/runs/01122026_100000/classes": classReport(),
    });
    renderAt("/runs/01122026_100000");
    const band = within(await screen.findByRole("region", { name: "How it learned" }));
    expect(await band.findByText("Within one grade")).toBeInTheDocument();
    expect(band.getByText("90.0%")).toBeInTheDocument();
    expect(band.getByText("+10.0 pts")).toBeInTheDocument();
    expect(band.getByText("Exact grade")).toBeInTheDocument();
    // Accuracy joins only to fill the band (it stands in for nothing here).
    expect(band.getByText("Accuracy")).toBeInTheDocument();
  });

  it("summarises the run in plain words and keeps every setting under 'All settings'", async () => {
    mockApi({
      "/api/runs/01122026_100000": {
        ...runDetail(),
        has_layers: false,
        command: "train_single_gpu.py --config x.yaml",
        devices: ["Tesla V100-PCIE-32GB"],
        gpus_used: 1,
        settings: [
          { name: "model.name", value: "vit_tiny_patch16_224" },
          { name: "model.img_size", value: "224" },
          { name: "training.lr", value: "0.0001" },
          { name: "training.precision", value: "amp" },
        ],
      },
    });
    renderAt("/runs/01122026_100000");
    const title = await screen.findByRole("heading", { name: "Run details" });
    const section = within(title.closest("section")!);
    expect(section.getByText("ViT-Ti/16 (vit_tiny_patch16_224)")).toBeInTheDocument();
    expect(section.getByText("224 × 224 px")).toBeInTheDocument();
    expect(section.getByText("mixed precision (AMP)")).toBeInTheDocument();
    expect(section.getByText("Tesla V100-PCIE-32GB")).toBeInTheDocument();
    const all = section.getByText("All settings").closest("details")!;
    expect(all).not.toHaveAttribute("open");
    expect(within(all).getByText("training.precision")).toBeInTheDocument();
    expect(within(all).getByText("train_single_gpu.py --config x.yaml")).toBeInTheDocument();
  });

  it("draws the block by epoch map of the activation RMS, and links to Inside the model", async () => {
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
    expect(screen.getByText(/Block 2 swings the most, peaking at epoch 2/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Heatmap of the activation RMS of 2 blocks/ })).toBeInTheDocument();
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
    renderAt("/runs/01122026_100000/inside?mode=bench");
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
