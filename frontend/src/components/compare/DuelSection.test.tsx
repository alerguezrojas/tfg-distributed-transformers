import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import { COMPARE_DARK } from "../../lib/compareCharts";
import { DuelScene } from "../../lib/relief3d/scene";
import { duelView } from "../../test/cloudFixtures";
import type { Ctx } from "./CompareSections";
import { DuelSection } from "./DuelSection";

const scene = vi.hoisted(() => ({
  setSides: vi.fn(), setData: vi.fn(), setEpoch: vi.fn(), setLook: vi.fn(), setSelected: vi.fn(), recenter: vi.fn(), dispose: vi.fn(), pick: vi.fn(),
}));
vi.mock("../../lib/relief3d/scene", () => ({ DuelScene: vi.fn(function () { return scene; }) }));

const IDS = ["r1", "r2", "r3"];
const ctx = { view: { runs: IDS.map((id) => ({ id })), series: IDS.map((id) => ({ run_ids: [id] })) }, runNames: ["ViT-S", "Swin-T", "ResNet-50"] } as unknown as Ctx;
let asked: string[] = [];

function Where() {
  return <output data-testid="where">{useLocation().search}</output>;
}

function open(view: object = duelView(), search = "", c = ctx) {
  asked = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    asked.push(url);
    return new Response(JSON.stringify(view));
  }));
  return render(
    <Providers client={createQueryClient()}>
      <MemoryRouter initialEntries={[`/compare${search}`]}><DuelSection c={c} ids={IDS} /><Where /></MemoryRouter>
    </Providers>,
  );
}
const group = async (title: string) => (await screen.findByRole("heading", { name: title })).closest("section")!;
const plain = (el: HTMLElement) => el.textContent!.replaceAll("\u00a0", " ");

beforeEach(() => vi.clearAllMocks());
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("two of the compared runs, image by image", () => {
  it("says who gets each image right, with the colours that the runs have above", async () => {
    open();
    const box = await group("Who gets it right");
    expect(within(box).getAllByRole("button").map(plain)).toEqual(["Only ViT-S25 %", "Only Swin-T25 %", "Both25 %", "Neither25 %"]);
    expect(scene.setSides).toHaveBeenLastCalledWith(COMPARE_DARK[0], COMPARE_DARK[1]);
    await userEvent.click(within(box).getByRole("button", { name: /Only Swin-T/ }));
    expect([...(scene.setLook.mock.lastCall![1] as Uint8Array)]).toEqual([0, 0, 1, 0]);
  });

  it("tells a real difference from one that may be chance", async () => {
    open();
    const box = await group("Which gets more right");
    expect(plain(box)).toContain("The difference may be chance: two networks just as good would give one like this or larger 40 % of the time.");
    expect(plain(box)).toContain("they give +25 points over the better one.");
    expect(plain(box)).toContain("On the 5,400 validation images.");
    cleanup();
    open(duelView({ chance: 0.001, joint: 0.5, joint_chance: 1 }));
    const other = plain(await group("Which gets more right"));
    expect(other).toContain("does not look like chance: two networks just as good would give one like this or larger < 1 % of the time.");
    expect(other).toContain("they do as well as the better one");
    cleanup();
    const even = duelView();
    open({ ...even, chance: 1, whole: false, images: 4, sides: even.sides!.map((s) => ({ ...s, right: 0.6 })) });
    const same = plain(await group("Which gets more right"));
    expect(same).toContain("Both are right as many times.");
    expect(same).toContain("On the 4 images the monitor follows");
    cleanup();
    open(duelView({ joint_chance: 0.3 }));
    expect(plain(await group("Which gets more right"))).toContain("+25 points over the better one, which may be chance (30 %).");
  });

  it("each network has its own map, and what is said of the zones goes for both", async () => {
    open();
    expect(await group("By zones")).toHaveTextContent("It goes by zones: there are kinds of image");
    await userEvent.click(screen.getByRole("button", { name: "By the second" }));
    expect(await group("By zones")).toHaveTextContent("It goes by zones: there are kinds of image");
    expect(screen.getByTestId("where")).toHaveTextContent("map=2");
    cleanup();
    open(duelView({ zones: "few" }));
    expect(await group("By zones")).toHaveTextContent("Hardly any image has a clear difference.");
  });

  it("does not mix the runs of now with the answers of the ones before", async () => {
    const at = (ids: string[]) => ({ view: { runs: ids.map((id) => ({ id })), series: ids.map((id) => ({ run_ids: [id] })) }, runNames: ids }) as unknown as Ctx;
    const answers: Record<string, object> = { "r1,r2,r3": duelView(), "r2,r3": { ...duelView(), runs: [{ id: "r2", epoch: 5 }, { id: "r3", epoch: 6 }], sides: duelView().sides!.map((s, i) => ({ ...s, id: IDS[i + 1]! })) } };
    vi.stubGlobal("fetch", vi.fn(async (url: string) => new Response(JSON.stringify(answers[new URL(url, "http://x").searchParams.get("runs")!]))));
    const client = createQueryClient();
    const page = (ids: string[], c: Ctx) => <Providers client={client}><MemoryRouter><DuelSection c={c} ids={ids} /></MemoryRouter></Providers>;
    const { rerender } = render(page(IDS, at(IDS)));
    await group("By class");
    rerender(page(["r2", "r3"], at(IDS)));                                      // the address changes before the comparison does
    rerender(page(["r2", "r3"], at(["r2", "r3"])));
    await vi.waitFor(() => expect(screen.getByRole("heading", { name: "Where r2 is nearer" })).toBeInTheDocument());
    rerender(page(IDS, at(["r2", "r3"])));                                      // and back: these answers name a run that is not above yet
    expect(screen.getByText("Reading the answers...")).toBeInTheDocument();
  });

  it("two runs of one series are told apart, with a colour that nobody has above", async () => {
    open(duelView(), "", { ...ctx, view: { ...ctx.view, series: [{ run_ids: ["r1", "r2"] }, { run_ids: ["r3"] }] } } as unknown as Ctx);
    await group("By class");
    expect(scene.setSides).toHaveBeenLastCalledWith(COMPARE_DARK[0], COMPARE_DARK[2]);
  });

  it("another pair can be chosen when the answers of this one cannot be read", async () => {
    open({ available: false, reason: "Cannot be read.", runs: duelView().runs });
    await userEvent.selectOptions(await screen.findByRole("combobox", { name: "First run" }), "ResNet-50");
    expect(screen.getByTestId("where")).toHaveTextContent("first=r3&second=r2");
  });

  it("without WebGL the figures are still there", async () => {
    vi.mocked(DuelScene).mockImplementationOnce(function () { throw new Error("no WebGL"); });
    open();
    expect(await screen.findByText(/WebGL/)).toBeInTheDocument();
    expect(await group("Which gets more right")).toBeInTheDocument();
  });

  it("follows an image and says what each one answers", async () => {
    open();
    await userEvent.click(await screen.findByRole("button", { name: "#5: a. ViT-S: a. Swin-T: b" }));
    const box = await group("Image followed");
    expect(box).toHaveTextContent("ViT-S is 75 points nearer the right answer.");
    expect(within(box).getByRole("link", { name: "Errors of Swin-T" })).toHaveAttribute("href", "/runs/r2/errors?view=samples&epoch=5&pos=5");
    expect(scene.setSelected).toHaveBeenLastCalledWith(1);
  });

  it("puts two others face to face, and turns them round if one is chosen twice", async () => {
    open();
    await userEvent.selectOptions(await screen.findByRole("combobox", { name: "Second run" }), "ResNet-50");
    expect(screen.getByTestId("where")).toHaveTextContent("first=r1&second=r3");
    await vi.waitFor(() => expect(asked.at(-1)).toBe("/api/compare/duel?runs=r1%2Cr2%2Cr3&first=r1&second=r3"));
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "First run" }), "Swin-T");
    expect(screen.getByTestId("where")).toHaveTextContent("first=r2&second=r1");
  });

  it("a link that names a run no longer compared is as if it named none", async () => {
    open(duelView(), "?first=gone&second=r2");
    await group("By class");
    expect(asked).toEqual(["/api/compare/duel?runs=r1%2Cr2%2Cr3&second=r2"]);
  });

  it("marks who says each class more, and warns of what that leaves out with several labels", async () => {
    open();
    const rows = within(await group("By class")).getAllByRole("row").slice(1).map(plain);
    expect(rows).toEqual(["a (2)100 %50 %", "b (1)0 %100 %", "c (1)0 %0 %"]);
    cleanup();
    open(duelView({ task: "multilabel", labels: [[0], [0, 1], [1], []] }));
    expect(await group("By class")).toHaveTextContent("The times it says it wrongly do not count.");
    expect(await group("Who gets it right")).toHaveTextContent("all of its labels and no other");
  });

  it("without embeddings there are figures and no canvas; without the same images, the reason; without monitor, nothing", async () => {
    const view = duelView();
    open({ ...view, sides: view.sides!.map((s) => ({ ...s, floor: null, drawn: null })) });
    expect(await group("By class")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "By zones" })).not.toBeInTheDocument();
    cleanup();
    open({ available: false, reason: "Other images.", runs: [{ id: "r1", epoch: 1 }] });
    expect(await screen.findByText("Other images.")).toBeInTheDocument();
    cleanup();
    open({ available: false, reason: "Other images.", runs: [] });
    await vi.waitFor(() => expect(asked).toHaveLength(1));
    await vi.waitFor(() => expect(screen.queryByRole("heading", { name: "Image by image" })).not.toBeInTheDocument());
  });
});
