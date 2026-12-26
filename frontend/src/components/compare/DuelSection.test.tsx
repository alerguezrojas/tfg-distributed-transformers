import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import { COMPARE_DARK } from "../../lib/compareCharts";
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
    cleanup();
    open(duelView({ chance: 0.001, joint: 0.5, joint_chance: 1 }));
    const other = plain(await group("Which gets more right"));
    expect(other).toContain("does not look like chance: two networks just as good would give one like this < 1 % of the time.");
    expect(other).toContain("they do not beat the better one");
    cleanup();
    open(duelView({ joint_chance: 0.3 }));
    expect(plain(await group("Which gets more right"))).toContain("+25 points over the better one, which may be chance (30 %).");
  });

  it("each network has its own map and its own zones", async () => {
    open();
    expect(await group("By zones")).toHaveTextContent("The differences group together");
    await userEvent.click(screen.getByRole("button", { name: "By the second" }));
    expect(await group("By zones")).toHaveTextContent("The differences are scattered");
    expect(screen.getByTestId("where")).toHaveTextContent("map=2");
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
