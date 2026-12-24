import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../../App";
import { depthView } from "../../test/depthFixtures";
import { runDetail } from "../../test/fixtures";

vi.mock("../EChart", () => ({ EChart: ({ label }: { label: string }) => <div data-testid="chart">{label}</div> }));

const ID = "01122026_100000";
const RUN = `/api/runs/${ID}`;
const open = (search = "?mode=depth", view: object = depthView(), has = true) => {
  const routes: Record<string, unknown> = { [RUN]: { ...runDetail(), has_depth: has }, [`${RUN}/depth`]: view };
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

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("where the network decides", () => {
  it("says by which block half of the answers are settled and shows those images", async () => {
    open();
    expect(await screen.findByRole("heading", { name: "Half of the answers are settled by block 2 of 3." })).toBeInTheDocument();
    expect(screen.getByText("The last block changes the answer of 50 % of the images.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Block 2: 2 images" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("link", { name: "#0: a, right" })).toHaveAttribute("href", `/runs/${ID}/errors?view=samples&epoch=4&pos=0`);
  });

  it("lists the images of the block that is clicked, the wrong ones first", async () => {
    open();
    const blocks = await screen.findByRole("region", { name: "Images settled at each block" });
    await userEvent.click(within(blocks).getByRole("button", { name: "Block 3: 2 images" }));
    expect(within(blocks).getByText(/Block 3: 2 images, 1 with a wrong final answer/)).toBeInTheDocument();
    expect(within(blocks).getAllByRole("link").map((a) => a.getAttribute("aria-label"))).toEqual(["#2: b, wrong", "#3: c, right"]);
    await userEvent.click(within(blocks).getByRole("button", { name: "Block 1: 0 images" }));
    expect(within(blocks).getByText("No image is settled at block 1.")).toBeInTheDocument();
  });

  it("opens on the epoch and the block of the address", async () => {
    open("?mode=depth&epoch=1&layer=3");
    expect(await screen.findByRole("heading", { name: "Half of the answers are settled by block 3 of 3." })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Block 3: 4 images" })).toHaveAttribute("aria-pressed", "true");
  });

  it("only shows how the images fall into order when the network cannot be read early", async () => {
    const v = depthView();
    open(undefined, { ...v, epochs: v.epochs!.map((e) => ({ ...e, settled: null, right: null, block: null, half: null })) });
    expect(await screen.findByRole("heading", { name: "At the end, 80 % of the neighbours of an image are of its class. After the first block it was 30 %." })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Images settled at each block" })).not.toBeInTheDocument();
    expect(screen.getByTestId("chart")).toBeInTheDocument();
  });

  it("speaks of shared labels when an image has several", async () => {
    const v = depthView({ task: "multilabel" });
    open(undefined, { ...v, epochs: v.epochs!.map((e) => ({ ...e, settled: null, right: null, block: null, half: null })) });
    expect(await screen.findByRole("heading", { name: "At the end, an image shares 80 % of the labels with its neighbours. After the first block it was 30 %." })).toBeInTheDocument();
  });

  it("names the images without the class of a binary run", async () => {
    open(undefined, depthView({ task: "binary", groups: ["malignant", "multiple", "none"], group: [0, 2, 2, 0] }));
    expect(await screen.findByRole("link", { name: "#1: Not malignant, right" })).toBeInTheDocument();
  });

  it("is not offered for a run that did not save it", async () => {
    open("?mode=depth", depthView(), false);
    expect(await screen.findByRole("heading", { name: "Inside the model" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Where it decides" })).not.toBeInTheDocument();
  });
});
