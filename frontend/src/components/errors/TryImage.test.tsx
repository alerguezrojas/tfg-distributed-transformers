import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import type { Classification, ClassifyInfo } from "../../lib/api";
import { TryImage } from "./TryImage";

const INFO: ClassifyInfo = { reason: "", weights: "last.pt", expects: "A mosaic of 16 tissue tiles.", medical: true, max_bytes: 20 * 1024 * 1024 };
const answer = (n: number): Classification => ({
  predicted: [`class ${n - 1}`],
  threshold_stored: true,
  classes: Array.from({ length: n }, (_, i) => ({ name: `class ${i}`, probability: i === n - 1 ? 0.5 : 0.5 / (n - 1) })),
});

function mockApi(info: ClassifyInfo, result: Classification | { detail: string }, status = 200) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url === "/api/launch/options") return new Response(JSON.stringify({ read_only: false, write_locked: false }));
    return init?.method === "POST" ? new Response(JSON.stringify(result), { status }) : new Response(JSON.stringify(info));
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

async function upload(name = "lesion.png", type = "image/png") {
  const input = await screen.findByLabelText(/^Image/);
  await vi.waitFor(() => expect(input).toBeEnabled());
  const file = new File(["x"], name, { type });
  await userEvent.upload(input, file, { applyAccept: false });
  return file;
}

const show = () =>
  render(
    <Providers client={createQueryClient()}>
      <TryImage runId="r1" />
    </Providers>,
  );

beforeEach(() => {
  URL.createObjectURL = vi.fn(() => "blob:preview");
  URL.revokeObjectURL = vi.fn();
});
afterEach(() => vi.unstubAllGlobals());

describe("try an image", () => {
  it("sends the file itself and shows the class, the image and every probability", async () => {
    const api = mockApi(INFO, answer(3));
    show();
    expect(await screen.findByText("A mosaic of 16 tissue tiles.")).toBeInTheDocument();
    expect(screen.getByText("Weights: last.pt")).toBeInTheDocument();
    const file = await upload("lesion.tif", "");
    expect(await screen.findByText("Predicted class")).toBeInTheDocument();
    const [url, init] = api.mock.calls.find(([, i]) => i?.method === "POST")!;
    expect(url).toBe("/api/runs/r1/classify");
    expect(init!.body).toBe(file);
    expect(init!.headers).toMatchObject({ "Content-Type": "image/tiff", "X-Paravit-Action": "classify" });
    expect(screen.getByRole("img", { name: "Uploaded image" })).toHaveAttribute("src", "blob:preview");
    expect(within(screen.getByRole("list", { name: "Probability of each class" })).getAllByRole("listitem")).toHaveLength(3);
    expect(screen.getByText(/not of its kind\. It is not valid for diagnosis\./)).toBeInTheDocument();
  });

  it("keeps the ten most probable of many classes", async () => {
    mockApi({ ...INFO, medical: false }, answer(14));
    show();
    await upload();
    expect(await screen.findByText("The 10 most probable of 14 classes")).toBeInTheDocument();
    const items = screen.getAllByRole("listitem");
    expect(items).toHaveLength(10);
    expect(items[0]).toHaveTextContent("class 13");
    expect(screen.queryByText(/diagnosis/)).not.toBeInTheDocument();
  });

  it("refuses another kind of file without sending it, and shows the server's error", async () => {
    const api = mockApi(INFO, { detail: "Another image is being classified: wait for it to end." }, 409);
    show();
    await upload("notes.txt", "text/plain");
    expect(await screen.findByRole("alert")).toHaveTextContent("Only PNG, JPEG, TIFF and BMP");
    expect(api.mock.calls.some(([, i]) => i?.method === "POST")).toBe(false);
    await upload();
    expect(await screen.findByText(/Another image is being classified/)).toBeInTheDocument();
  });

  it("is disabled with the reason when the run cannot classify", async () => {
    mockApi({ ...INFO, reason: "The checkpoint of this run is not on this machine." }, answer(2));
    show();
    expect(await screen.findByText("The checkpoint of this run is not on this machine.")).toBeInTheDocument();
    expect(screen.getByLabelText(/^Image/)).toBeDisabled();
  });
});
