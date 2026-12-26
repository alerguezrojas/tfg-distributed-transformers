import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { AppRoutes, Providers, createQueryClient } from "../../App";
import { cloudView } from "../../test/cloudFixtures";
import { runDetail } from "../../test/fixtures";

// jsdom has no WebGL: the scene is replaced by one that keeps what it is told.
const scene = vi.hoisted(() => ({
  setFrames: vi.fn(), setEpoch: vi.fn(), setLook: vi.fn(), setSelected: vi.fn(), setGuest: vi.fn(), spin: vi.fn(), recenter: vi.fn(), dispose: vi.fn(), pick: vi.fn(), broken: false,
}));
vi.mock("../../lib/cloud3d/scene", () => ({
  CloudScene: vi.fn(function () {
    if (scene.broken) throw new Error("no WebGL");
    return scene;
  }),
}));

const ID = "01122026_100000";
const RUN = `/api/runs/${ID}`;
const open = (search = "", view: object = cloudView()) => {
  const routes: Record<string, unknown> = { [RUN]: { ...runDetail(), has_cloud: true }, [`${RUN}/cloud`]: view };
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const found = routes[url.split("?")[0]!];
    return new Response(JSON.stringify(found ?? { detail: "Not found" }), { status: found ? 200 : 404 });
  }));
  render(
    <Providers client={createQueryClient()}>
      <MemoryRouter initialEntries={[`/runs/${ID}/inside${search}`]}><AppRoutes /></MemoryRouter>
    </Providers>,
  );
};

beforeEach(() => {
  scene.broken = false;
  vi.clearAllMocks();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("how the model learns, as a cloud", () => {
  it("is the entry of Inside the model and opens on the last epoch", async () => {
    open();
    expect(await screen.findByRole("heading", { name: "How it learns" })).toBeInTheDocument();
    expect(await screen.findByRole("slider", { name: "Epoch" })).toHaveAttribute("aria-valuetext", "Epoch 4");
    expect(scene.setEpoch).toHaveBeenLastCalledWith(1);
    expect(screen.getByText("Epoch 1: 16 %. At random it would be 33 %.")).toBeInTheDocument();
    expect(screen.getByText("c, with neighbours of b")).toBeInTheDocument();
  });

  it("follows an image: ring, picture, classes and a link to its page", async () => {
    open("?epoch=1&pos=9");
    const box = (await screen.findByRole("heading", { name: "Image followed" })).closest("section")!;
    expect(scene.setSelected).toHaveBeenLastCalledWith(3);
    expect(within(box).getByRole("link", { name: "Open it in Errors" })).toHaveAttribute("href", `/runs/${ID}/errors?view=samples&epoch=1&pos=9`);
    await userEvent.click(within(box).getByRole("button", { name: "Stop following" }));
    expect(scene.setSelected).toHaveBeenLastCalledWith(null);
  });

  it("a click on a point follows it and a turn of the camera does not", async () => {
    open();
    const canvas = (await screen.findByRole("slider", { name: "Epoch" })).closest(".on-slab")!.querySelector(".cursor-grab")!;
    scene.pick.mockReturnValue({ index: 2, x: 5, y: 5, left: false });
    fireEvent.pointerDown(canvas, { clientX: 5, clientY: 5 });
    fireEvent.pointerUp(canvas, { clientX: 60, clientY: 5 });
    expect(screen.queryByRole("heading", { name: "Image followed" })).not.toBeInTheDocument();
    fireEvent.pointerDown(canvas, { clientX: 5, clientY: 5 });
    fireEvent.pointerUp(canvas, { clientX: 6, clientY: 5 });
    expect(await screen.findByRole("heading", { name: "Image followed" })).toBeInTheDocument();
    expect(scene.setSelected).toHaveBeenLastCalledWith(2);
  });

  it("lights one class from the legend", async () => {
    open();
    await userEvent.click(await screen.findByRole("button", { name: /^b\s*1$/ }));
    expect([...(scene.setLook.mock.lastCall![1] as Uint8Array)]).toEqual([0, 0, 1, 0]);
  });

  it("plays from the first epoch to the last one and stops", async () => {
    open();
    const play = await screen.findByRole("button", { name: "Play the training" });
    vi.useFakeTimers();
    fireEvent.click(play);
    expect(scene.setEpoch).toHaveBeenLastCalledWith(0);
    act(() => void vi.advanceTimersByTime(1200));
    expect(scene.setEpoch).toHaveBeenLastCalledWith(1);
    act(() => void vi.advanceTimersByTime(1200));
    expect(screen.getByRole("button", { name: "Play the training" })).toBeInTheDocument();
    expect(scene.spin).toHaveBeenLastCalledWith(false);
  });

  it("with several labels per image shows one class at a time", async () => {
    open("", cloudView({ task: "multilabel", labels: [[1], [0, 1], [], [1, 2]] }));
    expect(await screen.findByRole("button", { name: /^b\s*3$/ })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByRole("button", { name: "Predicted" })).not.toBeInTheDocument();
  });

  it("with a single epoch there is nothing to play", async () => {
    const view = cloudView();
    open("", { ...view, epochs: view.epochs.slice(-1) });
    expect(await screen.findByText("Epoch 4, the only one with data. At random it would be 33 %.")).toBeInTheDocument();
    expect(screen.queryByRole("slider", { name: "Epoch" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Play the training" })).not.toBeInTheDocument();
  });

  it("says why there is no cloud", async () => {
    open("", { available: false, reason: "No embeddings here." });
    expect(await screen.findByText("No embeddings here.")).toBeInTheDocument();
  });

  it("says that the browser has no WebGL", async () => {
    scene.broken = true;
    open();
    expect(await screen.findByText(/WebGL/)).toBeInTheDocument();
  });
});
