import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import type { ArchitectureView, DiagnosisAnswer, EpochMap, LayerStudy, RunAlerts } from "../lib/api";
import { ThemeProvider } from "../lib/theme";
import { EPOCH_MAP, layerStudy, runAlerts, runDetail } from "../test/fixtures";
import { xrayAttention, xrayAttentionRect, xrayIndex, xrayIndexRect, xraySample, xraySampleRect, xrayStep } from "../test/xrayFixtures";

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
    renderAt(`/runs/${ID}/inside?mode=tour`);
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
    renderAt(`/runs/${ID}/inside?mode=tour`);
    expect(await screen.findByText("Block 2 strayed furthest: 2 at epoch 1, a peak of 8 at epoch 2 (× 4), and 2.5 at epoch 3.")).toBeInTheDocument();
    expect(screen.getByText("1 warnings and 0 critical alerts over the run, by epoch. These are the readings in plain words.")).toBeInTheDocument();
  });

  it("goes to the workbench from the last step and keeps it in the URL", async () => {
    mockApi(ROUTES);
    renderAt(`/runs/${ID}/inside?mode=tour`);
    await userEvent.click(await screen.findByRole("button", { name: "Open the layers" }));
    expect(await screen.findByRole("tab", { name: "Blocks", selected: true })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Layer by layer" })).toHaveAttribute("aria-pressed", "true");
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
    expect(screen.getByRole("button", { name: "Layer by layer" })).toHaveAttribute("aria-pressed", "true");
  });
});

describe("Inside the model: diagnosis", () => {
  const answers: DiagnosisAnswer[] = [
    { topic: "classes", level: "warn", question: "Does it fail at any class?", text: "The one it recognises least is ISUP 3.", advice: "Look at the ones it gets wrong." },
    { topic: "stable", level: "ok", question: "Was the training stable?", text: "Yes.", advice: "" },
    { topic: "test", level: "unknown", question: "Does it hold up with new images?", text: "It was not evaluated on test.", advice: "Evaluate it: paravit eval." },
  ];

  it("is the entry, answers each question and says where to look", async () => {
    mockApi({ ...ROUTES, [`${RUN}/diagnosis`]: { run_id: ID, answers } });
    renderAt(`/runs/${ID}/inside`);
    expect(await screen.findByRole("heading", { name: "One thing to look at" })).toBeInTheDocument();
    const [first, second] = within(screen.getByRole("list", { name: "Diagnosis" })).getAllByRole("listitem");
    expect(within(first!).getByText("Worth a look")).toBeInTheDocument();
    expect(within(first!).getByText("Look at the ones it gets wrong.")).toBeInTheDocument();
    expect(within(first!).getByRole("link", { name: "See the errors" })).toHaveAttribute("href", `/runs/${ID}/errors`);
    expect(within(second!).queryByText("What to do:")).not.toBeInTheDocument();
    // Nothing to see where nothing was measured.
    const untold = screen.getByRole("list", { name: "What cannot be told" });
    expect(within(untold).getByText("It was not evaluated on test. Evaluate it: paravit eval.")).toBeInTheDocument();
    expect(within(untold).queryByRole("link")).not.toBeInTheDocument();
  });

  it("says so when nothing needs a look", async () => {
    mockApi({ ...ROUTES, [`${RUN}/diagnosis`]: { run_id: ID, answers: answers.slice(1) } });
    renderAt(`/runs/${ID}/inside`);
    expect(await screen.findByRole("heading", { name: "Nothing that needs a look" })).toBeInTheDocument();
  });

  it("does not say all is well when nothing was measured", async () => {
    mockApi({ ...ROUTES, [`${RUN}/diagnosis`]: { run_id: ID, answers: answers.slice(2) } });
    renderAt(`/runs/${ID}/inside`);
    expect(await screen.findByRole("heading", { name: "This run saved too little to tell" })).toBeInTheDocument();
  });
});

describe("Inside the model without the monitor", () => {
  it("only has the diagnosis, and the alerts behind it", async () => {
    mockApi({ ...ROUTES, [RUN]: { ...runDetail(), has_layers: false } });
    renderAt(`/runs/${ID}/inside`);
    expect(await screen.findByRole("heading", { name: "Inside the model" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "How it works" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Answers" })).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(screen.getByRole("button", { name: "Layer by layer" }));
    expect(await screen.findByText(/trained without the monitor/)).toBeInTheDocument();
  });
});

describe("Inside the model: X-ray", () => {
  const XRAY = {
    ...ROUTES,
    [RUN]: { ...runDetail(), has_xray: true },
    [`${RUN}/xray`]: xrayIndex(),
    [`${RUN}/xray/sample`]: xraySample(),
    [`${RUN}/xray/attention`]: xrayAttention(),
    [`${RUN}/xray/step`]: xrayStep(),
  };
  const urls = (f: ReturnType<typeof mockApi>) => f.mock.calls.map((c) => String(c[0]));

  beforeEach(() => {
    // jsdom has no canvas: the maps are drawn on it, so there is nothing to check there.
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("offers the mode only when the run has a radiograph", async () => {
    mockApi(ROUTES);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByRole("button", { name: "Answers" })).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(screen.getByRole("button", { name: "How it works" }));
    expect(await screen.findByRole("heading", { name: "Inside the model, step by step" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "X-ray" })).not.toBeInTheDocument();
  });

  it("opens from the segmented control and keeps the mode in the URL", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=tour`);
    await userEvent.click(await screen.findByRole("button", { name: "How it works" }));
    await userEvent.click(screen.getByRole("button", { name: "X-ray" }));
    expect(await screen.findByRole("heading", { name: "One image, block by block" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "One training step, module by module" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "X-ray" })).toHaveAttribute("aria-pressed", "true");
  });

  it("shows the true and predicted class, the map in words and a scale that does not move with the depth", async () => {
    const f = mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText(/True class: benign\. Predicted: high \(70%\)\./)).toBeInTheDocument();
    expect(urls(f)).toContain(`${RUN}/xray/sample?epoch=3&sample=0`);
    expect(screen.getByRole("slider", { name: "Depth" })).toHaveAttribute("aria-valuetext", "Block 3 of 3 (backbone.blocks.2)");
    expect(screen.getByRole("img", { name: "Token energy at block 3: strongest at row 3, column 3 (4)." })).toBeInTheDocument();
    expect(screen.getByText("Linear colour scale, the same in every block: 0 to 4")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("slider", { name: "Depth" }), { target: { value: "1" } });
    expect(await screen.findByRole("img", { name: "Token energy at block 1: strongest at row 1, column 1 (1)." })).toBeInTheDocument();
    expect(screen.getByText("Linear colour scale, the same in every block: 0 to 4")).toBeInTheDocument();
  });

  it("changes the map layer and says what it shows", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=2`);
    await screen.findByText(/Length \(L2 norm\) of each patch token at the output of block 2/);
    await userEvent.click(screen.getByRole("button", { name: "How much the block rewrites" }));
    expect(await screen.findByText(/Size of what block 2 adds to each token/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Rollout" }));
    expect(await screen.findByText(/Attention rollout \(Abnar and Zuidema, 2020\)/)).toBeInTheDocument();
    expect(screen.getByRole("slider", { name: "Depth" })).toBeDisabled();
  });

  it("says a block that changes the shape of its input is not comparable, not zero", async () => {
    const nan = xraySample().token_change.map((m, b) => (b === 1 ? m.map((r) => r.map((): number | null => null)) : m));
    mockApi({ ...XRAY, [`${RUN}/xray/sample`]: xraySample({ token_change: nan }) });
    renderAt(`/runs/${ID}/inside?mode=xray&block=2&layer=token_change`);
    expect(await screen.findByText(/changes the shape of its input .* not comparable/)).toBeInTheDocument();
  });

  it("lays out the heads of the block and chooses one with a click", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=2&layer=attn`);
    expect(await screen.findByRole("heading", { name: "Heads of block 2" })).toBeInTheDocument();
    const h2 = screen.getByRole("button", { name: "Head 2 of block 2" });
    expect(screen.getByRole("button", { name: "Head 1 of block 2" })).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(h2);
    expect(h2).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Attention of one head" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/all on the scale of the block \(0 to 0\.4\)/)).toBeInTheDocument();
    expect(await screen.findByText(/How much attention the class token pays to each patch in head 2 of block 2/)).toBeInTheDocument();
  });

  it("asks where a patch looks when it is clicked and marks the nearest stored query", async () => {
    const f = mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=3&head=1`);
    const img = await screen.findByRole("img", { name: /^Token energy at block 3/ });
    const box = img.parentElement!;
    box.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 400, right: 400, bottom: 400, x: 0, y: 0, toJSON: () => ({}) });
    fireEvent.click(box, { clientX: 210, clientY: 250 });
    expect(await screen.findByText("Nearest stored query: row 3, column 3.")).toBeInTheDocument();
    expect(urls(f)).toContain(`${RUN}/xray/attention?epoch=3&sample=0&block=2&head=0`);
    expect(await screen.findByText(/Linear colour scale of this map only, from its minimum to its maximum: 0 to 0\.7/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Back to the map" }));
    expect(screen.queryByText("Nearest stored query: row 3, column 3.")).not.toBeInTheDocument();
  });

  it("can choose the query patch without the mouse", async () => {
    const f = mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=1`);
    await userEvent.selectOptions(await screen.findByRole("combobox", { name: "Query patch" }), "0");
    expect(await screen.findByText("Nearest stored query: row 2, column 2.")).toBeInTheDocument();
    expect(urls(f)).toContain(`${RUN}/xray/attention?epoch=3&sample=0&block=0&head=0`);
  });

  it("says that only the first images store where each patch looks", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&sample=1`);
    expect(await screen.findByText("Where each patch looks is stored only for images up to number 1.")).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Query patch" })).not.toBeInTheDocument();
  });

  it("shows only the token maps for a network without attention", async () => {
    mockApi({
      ...XRAY,
      [`${RUN}/xray`]: xrayIndex({ has_attention: false, heads: null, attention_rows: 0, query_index: [], attn_query: null }),
      [`${RUN}/xray/sample`]: xraySample({ attn_cls: null, attn_prefix: null, rollout: null, attn_query: null }),
    });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText(/no standard attention/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Head 1/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Rollout" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Token energy" })).toBeInTheDocument();
  });

  it("plays block by block only after pressing play, and stops at the last block", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=1`);
    const slider = await screen.findByRole("slider", { name: "Depth" });
    vi.useFakeTimers();
    act(() => vi.advanceTimersByTime(3000));
    expect(slider).toHaveAttribute("aria-valuetext", "Block 1 of 3 (backbone.blocks.0)");
    fireEvent.click(screen.getByRole("button", { name: "Play" }));
    act(() => vi.advanceTimersByTime(800));
    expect(screen.getByRole("slider", { name: "Depth" })).toHaveAttribute("aria-valuetext", "Block 2 of 3 (backbone.blocks.1)");
    act(() => vi.advanceTimersByTime(800));
    expect(screen.getByRole("slider", { name: "Depth" })).toHaveAttribute("aria-valuetext", "Block 3 of 3 (backbone.blocks.2)");
    act(() => vi.advanceTimersByTime(800));
    expect(screen.getByRole("button", { name: "Play" })).toBeInTheDocument();
  });

  it("does not play when the system asks for less motion", async () => {
    vi.stubGlobal("matchMedia", () => ({ matches: true }));
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByRole("button", { name: "Play" })).toBeDisabled();
    expect(screen.getByText(/Playback is off because the system asks for less motion/)).toBeInTheDocument();
  });

  it("tells the clock, the time per block and the time outside the modules", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText("Clock: GPU time, measured with CUDA events.")).toBeInTheDocument();
    expect(screen.getByLabelText("Block 2: forward 4 ms, backward 6 ms")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Time outside the modules" })).toBeInTheDocument();
    expect(screen.getByText(/The step took 30 ms\. 20.6 ms is measured.* The other 9.4 ms \(31%\) is time outside the modules/)).toBeInTheDocument();
  });

  it("separates the cost of the measurement from the time outside the modules", async () => {
    mockApi({ ...XRAY, [`${RUN}/xray/step`]: xrayStep({ overhead_ms: 4.4, outside_ms: 5 }) });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText(/The cost of the measurement itself.* is 4.4 ms\. The other 5 ms \(17%\) is time outside the modules/)).toBeInTheDocument();
  });

  it("says when the times are CPU wall time", async () => {
    mockApi({ ...XRAY, [`${RUN}/xray/step`]: xrayStep({ timer: "cpu_wall" }) });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText("Clock: CPU wall time (perf_counter), not GPU time.")).toBeInTheDocument();
  });

  it("folds the modules by block, opens a block and the card of a module", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    const group = await screen.findByRole("button", { expanded: false, name: /^Block 1/ });
    expect(screen.queryByRole("button", { name: /attn\.qkv Linear/ })).not.toBeInTheDocument();
    await userEvent.click(group);
    expect(group).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(screen.getByRole("button", { name: /attn\.qkv Linear/ }));
    expect(screen.getByRole("heading", { name: "Module backbone.blocks.0.attn.qkv" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Histogram of the output of backbone\.blocks\.0\.attn\.qkv, from -2 to 3/ })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Close the module card" }));
    expect(screen.queryByRole("heading", { name: "Module backbone.blocks.0.attn.qkv" })).not.toBeInTheDocument();
  });

  it("goes to a block from the strip of maps", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    await userEvent.click(await screen.findByRole("button", { name: "Go to block 2" }));
    expect(screen.getByRole("slider", { name: "Depth" })).toHaveAttribute("aria-valuetext", "Block 2 of 3 (backbone.blocks.1)");
    expect(screen.getByRole("button", { name: "Go to block 2" })).toHaveAttribute("aria-pressed", "true");
  });

  it("draws the step to scale and opens a module from a cell of the matrix", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByRole("img", { name: /^Bar of the step: Forward outside the blocks 0\.625 ms, Forward of the blocks 8 ms, Backward of the blocks 12 ms, Optimizer, loss, measuring and the rest 9\.4 ms$/ })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "attn.qkv, block 2: 3 ms" }));
    expect(screen.getByRole("heading", { name: "Module backbone.blocks.1.attn.qkv" })).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Measure" }), "off");
    expect(screen.getByRole("button", { name: "mlp.act, block 1: 15%" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^mlp\.act, block 2/ })).not.toBeInTheDocument();
  });

  it("shows the units off of an activation module and orders by time", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    await userEvent.click(await screen.findByRole("button", { name: "By time" }));
    const rows = screen.getAllByRole("button", { pressed: false }).filter((b) => /Linear|GELU|Conv2d/.test(b.textContent ?? ""));
    expect(rows[0]?.textContent).toMatch(/^Block 2: attn\.qkv Linear/);
    await userEvent.click(rows.find((b) => /GELU/.test(b.textContent ?? ""))!);
    expect(screen.getByText("Units off: the share of channels that never fire on these images.")).toBeInTheDocument();
  });

  it("puts the epoch of the step in the URL and asks for it", async () => {
    const f = mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&stepEpoch=2`);
    await screen.findByText("Clock: GPU time, measured with CUDA events.");
    expect(urls(f)).toContain(`${RUN}/xray/step?epoch=2`);
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Epoch of the step" }), "3");
    await waitFor(() => expect(urls(f)).toContain(`${RUN}/xray/step?epoch=3`));
  });

  it("says why there is nothing when the server has no radiograph", async () => {
    mockApi({ ...XRAY, [`${RUN}/xray`]: { ...xrayIndex(), available: false, reason: "This run has no radiograph." } });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText("This run has no radiograph.")).toBeInTheDocument();
  });

  it("reads a grid that is not square without swapping rows and columns", async () => {
    const f = mockApi({
      ...XRAY,
      [`${RUN}/xray`]: xrayIndexRect(),
      [`${RUN}/xray/sample`]: xraySampleRect(),
      [`${RUN}/xray/attention`]: xrayAttentionRect(),
    });
    renderAt(`/runs/${ID}/inside?mode=xray&block=3`);
    // The bump of block 3 is at row 2, column 5 of a 4 x 6 grid (0-based): row 3, column 6 as read.
    const img = await screen.findByRole("img", { name: "Token energy at block 3: strongest at row 3, column 6 (4)." });
    expect(screen.queryByText(/grid of patches/)).not.toBeInTheDocument();
    expect(screen.getByText(/coarser grid of 4 by 3 cells, each grouping 1 by 2 patches/)).toBeInTheDocument();
    const box = img.parentElement!;
    box.getBoundingClientRect = () => ({ left: 0, top: 0, width: 600, height: 400, right: 600, bottom: 400, x: 0, y: 0, toJSON: () => ({}) });
    fireEvent.click(box, { clientX: 560, clientY: 130 });       // row 1, column 5: nearest stored is (1, 4)
    expect(await screen.findByText("Nearest stored query: row 2, column 5.")).toBeInTheDocument();
    expect(urls(f)).toContain(`${RUN}/xray/attention?epoch=3&sample=0&block=2&head=0`);
    expect(await screen.findByText(/Each cell of the map adds up the attention to 1 by 2 patches/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /a cell is 1 by 2 patches/ })).toBeInTheDocument();
  });

  it("puts the chosen query in the URL and asks for it again on a new load", async () => {
    const f = mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=3&query=1`);
    expect(await screen.findByText("Nearest stored query: row 3, column 3.")).toBeInTheDocument();
    expect(urls(f)).toContain(`${RUN}/xray/attention?epoch=3&sample=0&block=2&head=0`);
  });

  it("gives the probability of every predicted class and tells none from no probabilities", async () => {
    mockApi({ ...XRAY, [`${RUN}/xray/sample`]: xraySample({ pred: [1, 2], probs: [0.1, 0.6, 0.55] }) });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText("Image 1. True class: benign. Predicted: low (60%), high (55%).")).toBeInTheDocument();
  });

  it("says no class passes the threshold, and no probabilities, as different things", async () => {
    mockApi({ ...XRAY, [`${RUN}/xray/sample`]: xraySample({ pred: [], probs: [0.1, 0.3, 0.2] }) });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText(/No class passes the threshold; the most likely is low \(30%\)/)).toBeInTheDocument();
    cleanup();
    mockApi({ ...XRAY, [`${RUN}/xray/sample`]: xraySample({ pred: [], probs: [] }) });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText(/No probabilities were stored for this epoch/)).toBeInTheDocument();
  });

  it("gives the attention and the rollout the scale of their own map and the token maps a common one", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=1&layer=attn`);
    // Block 1, head 1: values 0.02 to 0.2; the common scale of the layer would be 0 to 0.6.
    expect(await screen.findByText("Linear colour scale of this map only, from its minimum to its maximum: 0.020 to 0.2")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Scale of this map" })).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(screen.getByRole("button", { name: "Common scale for all blocks" }));
    expect(await screen.findByText("Linear colour scale, the same in every block: 0 to 0.6")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Common scale for all blocks" })).toHaveAttribute("aria-pressed", "true");
    // The heads of the block share the block's maximum, whatever the scale of the big map.
    expect(screen.getByText(/all on the scale of the block \(0 to 0\.2\)/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Rollout" }));
    expect(await screen.findByText(/Linear colour scale of this map only.*: 0\.030 to 0\.3/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Common scale for all blocks" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /^Heads of block/ })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Token energy" }));
    expect(await screen.findByText("Linear colour scale, the same in every block: 0 to 4")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Common scale for all blocks" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByRole("heading", { name: /^Heads of block/ })).not.toBeInTheDocument();
  });

  it("keeps the heads to choose from when a patch is chosen, where they pick the head it reads", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=2&query=0`);
    expect(await screen.findByRole("heading", { name: "Heads of block 2" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Common scale for all blocks" })).not.toBeInTheDocument();
  });

  it("writes the notes of the grid only where they apply", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    await screen.findByText(/Length \(L2 norm\)/);
    expect(screen.queryByText(/grid of patches/)).not.toBeInTheDocument();
    expect(screen.getByText(/coarser grid of 2 by 2 cells, each grouping 2 by 2 patches/)).toBeInTheDocument();
    cleanup();
    mockApi({
      ...XRAY,
      [`${RUN}/xray`]: xrayIndex({ has_attention: false, heads: null, attention_rows: 0, query_index: [], attn_query: null, key_grid: [] }),
      [`${RUN}/xray/sample`]: xraySample({ attn_cls: null, attn_prefix: null, rollout: null, attn_query: null }),
    });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText(/The maps use a 4 by 4 grid of patches/)).toBeInTheDocument();
    expect(screen.queryByText(/coarser grid/)).not.toBeInTheDocument();
  });

  it("does not round a small attention to the prefix down to zero", async () => {
    mockApi({ ...XRAY, [`${RUN}/xray/sample`]: xraySample({ attn_prefix: [0, 1, 2].map(() => [0.0009, 0.0042]) }) });
    renderAt(`/runs/${ID}/inside?mode=xray&block=2&layer=attn&head=1`);
    expect(await screen.findByText(/Less than 0\.1% of its attention goes to the prefix tokens/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Head 2 of block 2" }));
    expect(await screen.findByText(/0\.4% of its attention goes to the prefix tokens/)).toBeInTheDocument();
  });

  it("says how much of the attention goes to the prefix tokens", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=2&layer=attn&head=2`);
    expect(await screen.findByText(/10% of its attention goes to the prefix tokens and is not in the map/)).toBeInTheDocument();
  });

  it("says when no attention rows are stored at all", async () => {
    mockApi({ ...XRAY, [`${RUN}/xray`]: xrayIndex({ attention_rows: 0, query_index: [], key_grid: [] }) });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText("This radiograph stores no rows of where each patch looks.")).toBeInTheDocument();
  });

  it("can always pause while playing, even if the map changes to the rollout", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=1`);
    await userEvent.click(await screen.findByRole("button", { name: "Play" }));
    expect(screen.getByRole("button", { name: "Pause" })).toBeEnabled();
    await userEvent.click(screen.getByRole("button", { name: "Rollout" }));
    expect(screen.getByRole("button", { name: "Pause" })).toBeEnabled();
    await userEvent.click(screen.getByRole("button", { name: "Pause" }));
    expect(screen.getByRole("button", { name: "Play" })).toBeDisabled();
  });

  it("gives the forward of the whole block in its header and the leaf modules apart", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText("7 modules, forward 2.5 ms, of it 1.75 ms in its leaf modules".replace("7", "2"))).toBeInTheDocument();
    expect(screen.getByText(/what runs between them/)).toBeInTheDocument();
  });

  it("keeps the epoch and the block when going back to the workbench, and drops the rest", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&epoch=1&block=1&head=2&layer=attn`);
    await screen.findByRole("heading", { name: "One image, block by block" });
    await userEvent.click(screen.getByRole("button", { name: "Diagnosis" }));
    await userEvent.click(screen.getByRole("button", { name: "Layer by layer" }));
    expect(await screen.findByRole("heading", { name: "Block 1" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Alerts of epoch 1" })).toBeInTheDocument();
  });

  it("lists the epochs the server left out", async () => {
    mockApi({ ...XRAY, [`${RUN}/xray`]: xrayIndex({ notes: ["Sample radiograph of epoch 5 skipped: broken."] }) });
    renderAt(`/runs/${ID}/inside?mode=xray`);
    expect(await screen.findByText("Sample radiograph of epoch 5 skipped: broken.")).toBeInTheDocument();
  });

  it("leaves the mode for the workbench", async () => {
    mockApi(XRAY);
    renderAt(`/runs/${ID}/inside?mode=xray&block=2&head=2&layer=attn`);
    await screen.findByRole("heading", { name: "One image, block by block" });
    await userEvent.click(screen.getByRole("button", { name: "Diagnosis" }));
    await userEvent.click(screen.getByRole("button", { name: "Layer by layer" }));
    expect(await screen.findByRole("tab", { name: "Blocks", selected: true })).toBeInTheDocument();
  });
});
