import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { AppRoutes, Providers, createQueryClient } from "../../App";
import { reliefView, sheetsView } from "../../test/cloudFixtures";
import { runDetail } from "../../test/fixtures";

// jsdom has no WebGL: each scene is replaced by one that keeps what it is told.
const { sheets, relief } = vi.hoisted(() => {
  const fake = () => ({ setData: vi.fn(), setEpoch: vi.fn(), setLook: vi.fn(), setSelected: vi.fn(), setLayer: vi.fn(), spin: vi.fn(), recenter: vi.fn(), dispose: vi.fn(), pick: vi.fn() });
  return { sheets: fake(), relief: fake() };
});
vi.mock("../../lib/sheets3d/scene", () => ({ SheetsScene: vi.fn(function () { return sheets; }) }));
vi.mock("../../lib/relief3d/scene", () => ({ ReliefScene: vi.fn(function () { return relief; }) }));

const ID = "01122026_100000";
const RUN = `/api/runs/${ID}`;
function open(search: string, views: { sheets?: object; relief?: object } = {}) {
  const routes: Record<string, unknown> = {
    [RUN]: { ...runDetail(), has_cloud: true, has_sheets: true },
    [`${RUN}/sheets`]: views.sheets ?? sheetsView(), [`${RUN}/relief`]: views.relief ?? reliefView(),
  };
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const found = routes[url.split("?")[0]!];
    return new Response(JSON.stringify(found ?? { detail: "Not found" }), { status: found ? 200 : 404 });
  }));
  render(
    <Providers client={createQueryClient()}>
      <MemoryRouter initialEntries={[`/runs/${ID}/inside${search}`]}><AppRoutes /></MemoryRouter>
    </Providers>,
  );
}

beforeEach(() => vi.clearAllMocks());
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
const section = async (title: string) => (await screen.findByRole("heading", { name: title })).closest("section")!;

describe("the network block by block", () => {
  it("gives both figures of every block and how many training left as they were", async () => {
    open("?mode=sheets");
    const box = await section("From input to output");
    expect(box).toHaveTextContent("Neighbours of its class: 41 % after block 1 and 90 % after block 6. At random it would be 33 %. Training has hardly changed the first block.");
    expect(within(box).getAllByRole("row").slice(1).map((r) => r.textContent!.replaceAll("\u00a0", " "))).toEqual(["141 %2 %", "690 %40 %"]);
    expect(sheets.setEpoch).toHaveBeenLastCalledWith(1);
  });

  it.each([
    [[0.4, 0.6], "Training has changed every block."],
    [[0.4, 0], null],
  ])("with a changed first block (%j) says %s", async (same, said) => {
    const view = sheetsView();
    open("?mode=sheets", { sheets: { ...view, epochs: view.epochs.map((e) => ({ ...e, same: same.map((v) => 1 - v) })) } });
    const box = await section("From input to output");
    if (said) expect(box).toHaveTextContent(said);
    else expect(box).not.toHaveTextContent("Training has");
  });

  it("puts one sheet in front and goes back to all of them", async () => {
    open("?mode=sheets");
    const block = await screen.findByRole("button", { name: "Block 6" });
    expect(sheets.setLayer).toHaveBeenLastCalledWith(null);
    await userEvent.click(block);
    expect(sheets.setLayer).toHaveBeenLastCalledWith(1);
    expect(block).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(screen.getByRole("button", { name: "See every block" }));
    expect(sheets.setLayer).toHaveBeenLastCalledWith(null);
  });

  it("before training it does not speak of what training changed", async () => {
    open("?mode=sheets&epoch=0");
    expect(await screen.findByRole("slider", { name: "Epoch" })).toHaveAttribute("aria-valuetext", "Before training");
    expect(await section("From input to output")).not.toHaveTextContent("Training has");
  });

  it("without the network before training it leaves the change out and says why", async () => {
    const view = sheetsView();
    open("?mode=sheets", { sheets: { ...view, epochs: view.epochs.slice(1).map((e) => ({ ...e, same: null })) } });
    const box = await section("From input to output");
    expect(within(box).queryByRole("columnheader", { name: "Change" })).not.toBeInTheDocument();
    expect(screen.getByText(/did not keep how the network was before training/)).toBeInTheDocument();
  });
});

describe("the relief of errors", () => {
  it("counts the images with a high error and tells the ones that fail together from the lone ones", async () => {
    open("?mode=relief");
    expect(await section("Images with a high error")).toHaveTextContent("50 %2 of 4. Before training: 100 %.");
    const zones = await section("In difficult zones: 1");
    expect(within(zones).getByText("a, answered as b")).toBeInTheDocument();
    expect(within(zones).getByRole("button", { name: "#5: a, answered as b" })).toBeInTheDocument();
    expect(within(await section("Lone failures: 1")).getByRole("button", { name: "#9: c, answered as b" })).toBeInTheDocument();
  });

  it("follows an image with its error and that of its neighbours", async () => {
    open("?mode=relief");
    await userEvent.click(await screen.findByRole("button", { name: "#5: a, answered as b" }));
    const box = await section("Image followed");
    expect(box).toHaveTextContent("Its error75 %");
    expect(box).toHaveTextContent("Error of its neighbours20 %");
    expect(relief.setSelected).toHaveBeenLastCalledWith(1);
  });

  it("from before training the link to its page has no epoch", async () => {
    open("?mode=relief&epoch=0&pos=5");
    expect(within(await section("Image followed")).getByRole("link", { name: "Open it in Errors" })).toHaveAttribute("href", `/runs/${ID}/errors?view=samples&pos=5`);
  });

  it("with several labels per image says which one counts and no confusion", async () => {
    open("?mode=relief", { relief: reliefView({ task: "multilabel", labels: [[0], [0, 1], [1], []] }) });
    expect(await section("Images with a high error")).toHaveTextContent("the one answered worst counts");
    expect(within(await section("In difficult zones: 1")).getByRole("button", { name: "#5: a, b" })).toBeInTheDocument();
    expect(screen.queryByText(/answered as/)).not.toBeInTheDocument();
  });

  it("says why there is none", async () => {
    open("?mode=relief", { relief: { available: false, reason: "No map here." } });
    expect(await screen.findByText("No map here.")).toBeInTheDocument();
  });
});
