import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import { ErrorsCtx, type ErrorsContext } from "./context";
import { SamplesView } from "./SamplesView";

const HEADER = { available: true, epoch: 2, task: "multiclass", classes: ["a", "b"], n: 2 };
const ROW = { pos: 0, true: "a", pred: "b", confidence: 0.8, correct: false, loss: 1.6, flip: "none", top: [{ index: 1, name: "b", prob: 0.8 }] };
const ANSWER = {
  predicted: ["b"], threshold_stored: true, classes: [{ name: "a", probability: 0.3 }, { name: "b", probability: 0.7 }],
  explanation: { reason: "", grid: 2, target: "b", under: false, covered: 0.25, before: 0.7, hot: 0.2, moved: 0.68, clear: true, maps: [{ name: "a", drops: [[-0.4, 0], [0, 0]] }, { name: "b", drops: [[0.4, 0], [0, 0]] }] },
};
const NO_MAP = { ...ANSWER, explanation: { reason: "The map would take more than 90 s", maps: [] } };

function show({ search = "", samples = "", readOnly = false, reply = ANSWER as object, status = 200 } = {}) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") return new Response(JSON.stringify(reply), { status });
    if (url === "/api/launch/options") return new Response(JSON.stringify({ read_only: readOnly, write_locked: false }));
    if (url.endsWith("/classify")) return new Response(JSON.stringify({ reason: "", samples, weights: "best.pt", expects: "", medical: true, max_bytes: 1 }));
    if (/samples\/\d+\?/.test(url)) return new Response(JSON.stringify({ ...HEADER, row: { ...ROW, pos: Number(/samples\/(\d+)/.exec(url)![1]) }, has_cam: true, cam_class: "b", epochs: [2], lines: [] }));
    return new Response(JSON.stringify({ ...HEADER, total: 2, offset: 0, rows: [ROW, { ...ROW, pos: 1 }], has_images: true }));
  });
  vi.stubGlobal("fetch", fetchMock);
  const ctx = { id: "r1", ov: { ...HEADER, epochs: [2] }, scope: { source: "val", epoch: 2 }, live: false, setData: vi.fn(), setThreshold: vi.fn(), openView: vi.fn() } as unknown as ErrorsContext;
  render(
    <Providers client={createQueryClient()}>
      <ErrorsCtx.Provider value={ctx}>
        <MemoryRouter initialEntries={[`/${search}`]}><SamplesView /></MemoryRouter>
      </ErrorsCtx.Provider>
    </Providers>,
  );
  return fetchMock;
}

const open = async (pos = 0) => userEvent.click((await screen.findAllByRole("button", { name: /True a/ }))[pos]!);
const BUTTON = { name: "See what the answer rests on" };

afterEach(() => vi.unstubAllGlobals());

it("opens the sample of a link above the others", async () => {
  show({ search: "?view=samples&pos=7" });
  const opened = await screen.findByText(/^Sample #7/);
  const grid = await screen.findByText(/#0/);
  expect(opened.compareDocumentPosition(grid) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

describe("what the answer to a monitored sample rests on", () => {
  it("asks for the sample, lays the map over its image and tells what the saved weights answer", async () => {
    const api = show();
    await open();
    await userEvent.click(await screen.findByRole("button", BUTTON));
    const verdict = await screen.findByText("The probability of b rests on the orange parts.");
    expect(verdict.closest('[role="status"]')).toHaveFocus();
    const [url, init] = api.mock.calls.find(([, i]) => i?.method === "POST")!;
    expect(url).toBe("/api/runs/r1/errors/samples/0/explain");
    expect(init!.headers).toMatchObject({ "X-Paravit-Action": "classify" });
    expect(screen.getByText(/The saved weights \(best\.pt\) answer b \(70\.0 %\)\. They may not be those of epoch 2\. It is not valid/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /^Parts of the image that hold up b/ })).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Class"), "a");
    expect(screen.getByRole("img", { name: /^Parts of the image that hold up a/ })).toBeInTheDocument();
  });

  it("keeps the map of each sample apart", async () => {
    const api = show();
    await open();
    await userEvent.click(await screen.findByRole("button", BUTTON));
    await screen.findByText(/rests on the orange parts/);
    await open(1);
    expect(await screen.findByRole("button", BUTTON)).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: /^Parts of the image/ })).not.toBeInTheDocument();
    await open(0);
    expect(await screen.findByText(/rests on the orange parts/)).toBeInTheDocument();
    expect(api.mock.calls.filter(([, i]) => i?.method === "POST")).toHaveLength(1);
  });

  it("says that Grad-CAM is only a guide where its map is shown", async () => {
    show();
    await open();
    expect(screen.queryByText(/It is only a guide/)).not.toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: "Grad-CAM" }));
    expect(screen.getByText(/It is only a guide/)).toBeInTheDocument();
  });

  it.each([[{ samples: "There is no checkpoint." }, "There is no checkpoint."], [{ readOnly: true }, "read-only mode"]])("tells why it cannot be asked (%o)", async (setup, why) => {
    show(setup);
    await open();
    expect(await screen.findByText(new RegExp(`cannot be shown\\. .*${why}`))).toBeInTheDocument();
    expect(screen.queryByRole("button", BUTTON)).not.toBeInTheDocument();
  });

  it("shows the error of the server and lets it be asked again", async () => {
    show({ reply: { detail: "Another image is being explained" }, status: 409 });
    await open();
    await userEvent.click(await screen.findByRole("button", BUTTON));
    expect(await screen.findByRole("alert")).toHaveTextContent("Another image is being explained");
    expect(screen.getByRole("button", BUTTON)).toBeEnabled();
  });

  it("without a map leaves the image as it was and gives the reason", async () => {
    show({ reply: NO_MAP });
    await open();
    await userEvent.click(await screen.findByRole("button", BUTTON));
    expect(await screen.findByText(/more than 90 s/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "What it rests on" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", BUTTON)).toBeEnabled(); // it can be asked again
  });

  it("does not move the focus or the layer when the answer comes with another sample open", async () => {
    let reply = () => {};
    const api = show();
    const real = api.getMockImplementation()!;
    api.mockImplementation((url: string, init?: RequestInit) =>
      init?.method === "POST" ? new Promise((r) => (reply = () => r(new Response(JSON.stringify(ANSWER))))) : real(url, init),
    );
    await open();
    await userEvent.click(await screen.findByRole("button", BUTTON));
    await open(1);
    const other = await screen.findByRole("button", BUTTON);
    const order = screen.getByLabelText("Order");
    order.focus();
    reply();
    await new Promise((r) => setTimeout(r, 50));
    expect(order).toHaveFocus();
    expect(other).toBeEnabled();
    await open(0);
    expect(await screen.findByText(/rests on the orange parts/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Image" })).toHaveAttribute("aria-pressed", "true");
  });
});
