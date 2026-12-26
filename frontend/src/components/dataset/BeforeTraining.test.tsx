import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter, useLocation } from "react-router-dom";
import { Providers, createQueryClient } from "../../App";
import type { DatasetMap, MapState } from "../../lib/api";
import { datasetMap } from "../../test/cloudFixtures";
import { BeforeTraining } from "./BeforeTraining";

// jsdom has no WebGL: the scene is replaced by one that keeps what it is told.
const scene = vi.hoisted(() => ({ setFrames: vi.fn(), setEpoch: vi.fn(), setLook: vi.fn(), setSelected: vi.fn(), setNear: vi.fn(), recenter: vi.fn(), dispose: vi.fn(), pick: vi.fn() }));
vi.mock("../../lib/cloud3d/scene", () => ({ CloudScene: vi.fn(function () { return scene; }) }));

const URL = "/api/datasets/x/map";
const state = (over: Partial<MapState> = {}): MapState => ({ task: "multiclass", reason: "", networks: ["resnet", "vit_small"], network: "vit_small", state: "none", share: null, error: "", made: null, made_with: "", stale: false, ...over });
const MADE = { made: 1_798_000_000, made_with: "vit_small" };

const Address = () => <output data-testid="address">{useLocation().search}</output>;

function open(first: MapState, { points = datasetMap(), options = {}, search = "", after }: { points?: DatasetMap; options?: object; search?: string; after?: MapState | { detail: string } } = {}) {
  const sent: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") {
      sent.push(JSON.parse(String(init.body)));
      return new Response(JSON.stringify(after), { status: after && "detail" in after ? 409 : 200 });
    }
    const body = url === URL ? first : url === `${URL}/points` ? points : { read_only: false, write_locked: false, ...options };
    return new Response(JSON.stringify(body), { status: 200 });
  }));
  render(<Providers client={createQueryClient()}><MemoryRouter initialEntries={[`/datasets/x${search}`]}><BeforeTraining dataset="x" /><Address /></MemoryRouter></Providers>);
  return sent;
}

beforeEach(() => vi.clearAllMocks());
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("asking for the map of a dataset", () => {
  it("offers it with the usual network, or with another one", async () => {
    const sent = open(state(), { after: state({ state: "running", share: 0.4 }) });
    const network = await screen.findByRole("combobox", { name: "Network that looks" });
    expect(network).toHaveValue("vit_small");
    await userEvent.selectOptions(network, "resnet");
    await waitFor(() => expect(screen.getByRole("button", { name: "Look at the dataset" })).toBeEnabled());
    await userEvent.click(screen.getByRole("button", { name: "Look at the dataset" }));
    expect(sent).toEqual([{ network: "resnet" }]);
    expect(await screen.findByText(/^Reading images: 40/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Look at the dataset" })).not.toBeInTheDocument();
  });

  it("says why it cannot be made, and why it was not", async () => {
    open(state({ reason: "The data is not on this machine." }));
    expect(await screen.findByText("The data is not on this machine.")).toBeInTheDocument();
    expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
    cleanup();
    open(state({ state: "failed", error: "no weights" }), { after: { detail: "The GPU is in use" } });
    expect(await screen.findByRole("alert")).toHaveTextContent("It could not be done: no weights");
    await waitFor(() => expect(screen.getByRole("button", { name: "Look at the dataset" })).toBeEnabled());
    await userEvent.click(screen.getByRole("button", { name: "Look at the dataset" }));
    expect(await screen.findByText("The GPU is in use")).toBeInTheDocument();
  });

  it("only offers it where the web can write", async () => {
    open(state(), { options: { read_only: true } });
    expect(await screen.findByText(/read-only mode/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Look at the dataset" })).toBeDisabled();
  });

  it("keeps the one there was where it can no longer be made", async () => {
    open(state({ ...MADE, stale: true, reason: "The data is not on this machine." }));
    expect(await screen.findByText(/Seen by vit_small on .*The dataset has changed since then\./)).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Right without training" })).toBeInTheDocument();
  });
});

describe("the map", () => {
  it("draws one still cloud and says what a training has to beat", async () => {
    open(state(MADE));
    const floor = (await screen.findByRole("heading", { name: "Right without training" })).closest("section")!;
    expect(within(floor).getByText(/^73/)).toBeInTheDocument();
    expect(floor).toHaveTextContent(/Always the most common class: 67/);
    expect(scene.setFrames.mock.lastCall![0]).toHaveLength(1);
    expect(scene.setEpoch).toHaveBeenLastCalledWith(0);
    const hard = screen.getByRole("heading", { name: "Hardest classes" }).closest("section")!;
    expect(within(hard).getAllByRole("listitem")).toHaveLength(1);                         // one is near no other class
    expect(hard).toHaveTextContent(/near a: 80/);
    expect(hard).toHaveTextContent(/In validation: .*Classes with fewer than 5 images looked at are not listed\./);
    expect(screen.getByText(/^No: test has images unlike/)).toBeInTheDocument();
  });

  it("opens an image with the ones it is like, and lets go of it", async () => {
    open(state(MADE));
    await userEvent.click(await screen.findByRole("button", { name: "#9: c, among images of a" }));
    expect(screen.getByTestId("address")).toHaveTextContent("?image=5");
    expect(scene.setSelected).toHaveBeenLastCalledWith(5);
    expect(scene.setNear).toHaveBeenLastCalledWith([0, 1]);
    const box = screen.getByRole("heading", { name: "Image chosen" }).closest("section")!;
    expect(box).toHaveTextContent("Test, position 9");
    expect(box).toHaveTextContent("The 2 most similar of train: a (2).");
    expect(within(box).getByRole("img", { name: "c" })).toHaveAttribute("src", `${URL}/images/5?v=${MADE.made}`);
    await userEvent.click(within(box).getByRole("button", { name: "Close" }));
    expect(scene.setNear).toHaveBeenLastCalledWith([]);
  });

  it("colours by class, split or neighbours; the address keeps it", async () => {
    open(state(MADE), { search: "?map=near&only=0&image=99" });
    expect(await screen.findByRole("button", { name: "Neighbours" })).toHaveAttribute("aria-pressed", "true");
    expect([...scene.setLook.mock.lastCall![1]]).toEqual([0, 0, 1, 1, 0, 1]);
    expect(scene.setSelected).toHaveBeenLastCalledWith(null);                              // there is no image 99
    await userEvent.click(screen.getByRole("button", { name: "Split" }));
    expect(screen.getByTestId("address")).toHaveTextContent("?map=split&image=99");
    await userEvent.click(screen.getByRole("button", { name: /^Test ?1$/ }));
    expect([...scene.setLook.mock.lastCall![1]]).toEqual([0, 0, 0, 0, 0, 1]);
  });

  it("with several labels per image there is no accuracy nor doubtful ones", async () => {
    open(state(MADE), { points: datasetMap({ task: "multilabel", guess: [], copying: null, largest: null, classes: [], doubtful: [], n_doubtful: 0 }), search: "?map=near" });
    expect(await screen.findByRole("heading", { name: "Labels shared with the neighbours" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^No label in common/ })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Images worth a look" })).not.toBeInTheDocument();
    expect(screen.queryByText(/the more often the trained networks fail/)).not.toBeInTheDocument();
    expect(screen.getByText("Two images without any label count as alike.")).toBeInTheDocument();
  });

  it("does not offer with several labels per image what it will not tell", async () => {
    open(state({ task: "multilabel" }));
    expect(await screen.findByText(/^It tells whether similar images share labels/)).toBeInTheDocument();
    expect(screen.queryByText(/which classes will be hard/)).not.toBeInTheDocument();
  });
});
