import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { AppRoutes, Providers, createQueryClient } from "../../App";
import type { Classification, ClassifyInfo } from "../../lib/api";
import { cloudView } from "../../test/cloudFixtures";
import { runDetail } from "../../test/fixtures";

const scene = vi.hoisted(() => ({
  setFrames: vi.fn(), setEpoch: vi.fn(), setLook: vi.fn(), setSelected: vi.fn(), setGuest: vi.fn(), spin: vi.fn(), recenter: vi.fn(), dispose: vi.fn(), pick: vi.fn(),
}));
vi.mock("../../lib/cloud3d/scene", () => ({ CloudScene: vi.fn(function () { return scene; }) }));

const ID = "01122026_100000";
const RUN = `/api/runs/${ID}`;
const INFO: ClassifyInfo = { reason: "", samples: "", weights: "best.pt", expects: "", medical: "unknown", max_bytes: 100 };
const PLACE = { reason: "", epoch: 4, axes: 4, xyz: [1, 2, 3], near: [9, 3, 5], rarity: 0.848, strange: false };
const answer = (place: object): Classification => ({
  predicted: ["a"], threshold_stored: true, classes: [{ name: "a", probability: 0.8 }, { name: "b", probability: 0.2 }], place: { ...PLACE, ...place },
});

function open({ info = {}, result = answer({}), status = 200, search = "", readOnly = false }: { info?: Partial<ClassifyInfo>; result?: object; status?: number; search?: string; readOnly?: boolean } = {}) {
  const routes: Record<string, unknown> = {
    [RUN]: { ...runDetail(), has_cloud: true }, [`${RUN}/cloud`]: cloudView(), [`${RUN}/classify`]: { ...INFO, ...info },
    "/api/launch/options": { read_only: readOnly, write_locked: false },
  };
  const api = vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") return new Response(JSON.stringify(result), { status });
    const found = routes[url.split("?")[0]!];
    return new Response(JSON.stringify(found ?? { detail: "Not found" }), { status: found ? 200 : 404 });
  });
  vi.stubGlobal("fetch", api);
  render(
    <Providers client={createQueryClient()}>
      <MemoryRouter initialEntries={[`/runs/${ID}/inside${search}`]}><AppRoutes /></MemoryRouter>
    </Providers>,
  );
  return api;
}

async function upload(name = "field.png") {
  const input = await screen.findByLabelText("Choose an image");
  await vi.waitFor(() => expect(input).toBeEnabled());
  await userEvent.upload(input, new File(["x"], name, { type: "image/png" }));
}
const box = async () => (await screen.findByRole("heading", { name: "An image of your own" })).closest("section")!;

beforeEach(() => {
  vi.clearAllMocks();
  URL.createObjectURL = vi.fn(() => "blob:preview");
  URL.revokeObjectURL = vi.fn();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("an image of the user in the cloud", () => {
  it("falls among the ones it is most alike to, at the epoch of the weights", async () => {
    const api = open({ search: "?epoch=1&pos=9" });
    await upload();
    expect(await screen.findByText("The 3 most alike")).toBeInTheDocument();
    await vi.waitFor(() => expect(screen.getByRole("slider", { name: "Epoch" })).toHaveAttribute("aria-valuetext", "Epoch 4"));
    expect(api.mock.calls.find(([, i]) => i?.method === "POST")![0]).toBe(`${RUN}/classify?place=true`);
    expect(scene.setGuest).toHaveBeenLastCalledWith({ frame: 1, xyz: [1, 2, 3], near: [3, 0, 1] });
    const section = await box();
    expect(section.textContent!.replaceAll("\u00a0", " ")).toContain("a (80 %)");
    expect([...section.querySelectorAll("dd")].slice(1).map((d) => d.textContent)).toEqual(["a: 2", "c: 1"]);
    expect(section).toHaveTextContent("It is at a normal distance from its neighbours: 84 % of the followed images are closer to theirs.");
    expect(screen.queryByRole("heading", { name: "Image followed" })).not.toBeInTheDocument();
    expect(section).toHaveTextContent(/If the images are medical/);
  });

  it.each([
    [0.995, "than 99 % of the followed images are from theirs"],
    [1, "than any of the followed images is from theirs"],
  ])("warns when it is like nothing the network knows (%s)", async (rarity, why) => {
    open({ result: answer({ strange: true, rarity }) });
    await upload();
    expect(await screen.findByText("It is like nothing the network knows.")).toBeInTheDocument();
    expect(await box()).toHaveTextContent(why);
  });

  it("is not drawn on the axes of another epoch, and can be placed again", async () => {
    const api = open({ result: answer({ epoch: 1, axes: 1 }) });              // the cloud already goes by epoch 4
    await upload();
    expect(await screen.findByText(/The training has moved on/)).toBeInTheDocument();
    expect(scene.setGuest.mock.calls.every(([g]) => g === null)).toBe(true);
    expect(await box()).toHaveTextContent("The 3 most alike");
    const sent = () => api.mock.calls.filter(([, i]) => i?.method === "POST").length;
    expect(sent()).toBe(1);
    await userEvent.click(screen.getByRole("button", { name: "Place it again" }));
    await vi.waitFor(() => expect(sent()).toBe(2));
  });

  it("is taken out, and offers its epoch when another one is seen", async () => {
    open();
    await upload();
    await screen.findByText("The 3 most alike");
    await userEvent.click(screen.getByRole("button", { name: "Play the training" }));
    await userEvent.click(await screen.findByRole("button", { name: /Go to: Epoch 4/ }));
    await vi.waitFor(() => expect(screen.getByRole("slider", { name: "Epoch" })).toHaveAttribute("aria-valuetext", "Epoch 4"));
    await userEvent.click(screen.getByRole("button", { name: "Remove" }));
    expect(scene.setGuest).toHaveBeenLastCalledWith(null);
    expect(screen.queryByText("The 3 most alike")).not.toBeInTheDocument();
  });

  it("gives the answer without a place when the cloud has none, and says why", async () => {
    open({ result: answer({ reason: "The epoch of the weights has no embeddings.", epoch: null, xyz: null, near: null, rarity: null }) });
    await upload();
    expect(await screen.findByText("The epoch of the weights has no embeddings.")).toBeInTheDocument();
    expect(await box()).toHaveTextContent("80");
    expect(scene.setGuest).toHaveBeenLastCalledWith(null);
  });

  it("says what fails: the file, the server, the run or a read-only page", async () => {
    open({ info: { max_bytes: 0 } });
    await upload();
    expect(await screen.findByRole("alert")).toBeInTheDocument();
    cleanup();
    open({ result: { detail: "The image cannot be read whole." }, status: 422 });
    await upload();
    expect(await screen.findByRole("alert")).toHaveTextContent("The image cannot be read whole.");
    cleanup();
    open({ info: { reason: "There is no checkpoint of this run." } });
    expect(await screen.findByText("There is no checkpoint of this run.")).toBeInTheDocument();
    expect(screen.queryByLabelText("Choose an image")).not.toBeInTheDocument();
    cleanup();
    open({ readOnly: true });
    await vi.waitFor(async () => expect(await box()).toHaveTextContent(/read-only/));
  });
});
