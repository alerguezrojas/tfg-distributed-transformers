import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import type { RunInspection } from "../../lib/api";
import { FromWeights } from "./FromWeights";

const lacks = (over: Partial<RunInspection> = {}): RunInspection => ({ missing: "everything", possible: true, state: "none", share: null, error: "", added: null, ...over });

/** ``answers``: what the page reads, one after the other; the last one stays. */
function show(answers: RunInspection[], { posted = answers[0]!, status = 200, blocks = true, readOnly = false }: { posted?: object; status?: number; blocks?: boolean; readOnly?: boolean } = {}) {
  const left = [...answers];
  const api = vi.fn(async (url: string, init?: RequestInit) => {
    if (url === "/api/launch/options") return new Response(JSON.stringify({ read_only: readOnly, write_locked: false }));
    if (init?.method === "POST") return new Response(JSON.stringify(posted), { status });
    return new Response(JSON.stringify(left.length > 1 ? left.shift() : left[0]));
  });
  vi.stubGlobal("fetch", api);
  const client = createQueryClient();
  const invalidate = vi.spyOn(client, "invalidateQueries");
  const { container } = render(<Providers client={client}><FromWeights runId="r1" blocks={blocks} /></Providers>);
  return { api, invalidate, container };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("what the weights of a run can still tell", () => {
  it("offers it, follows it and says which epoch it is of", async () => {
    const { api, invalidate } = show(
      [lacks(), lacks({ state: "running", share: 0.4 }), lacks({ missing: "nothing", added: { epoch: 7, everything: true } })],
      { posted: lacks({ state: "running" }) },
    );
    const button = await screen.findByRole("button", { name: "Work it out" });
    await vi.waitFor(() => expect(button).toBeEnabled());
    expect(screen.getByText(/predictions of each image are missing/)).toBeInTheDocument();
    await userEvent.click(button);
    const [url, init] = api.mock.calls.find(([, i]) => i?.method === "POST")!;
    expect(url).toBe("/api/runs/r1/inspection");
    expect(init!.headers).toMatchObject({ "X-Paravit-Action": "inspect" });
    expect(await screen.findByRole("status")).toHaveTextContent("Reading the weights.");
    await vi.waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Reading the validation set: 40 %."), 3000);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(await screen.findByText(/of epoch 7 only/, {}, { timeout: 3000 })).toBeInTheDocument();
    // The rest of the page is read again: it has views that it did not have.
    const { predicate } = invalidate.mock.calls.at(-1)![0]!;
    expect(predicate!({ queryKey: ["run", "r1"] } as never)).toBe(true);
    expect(predicate!({ queryKey: ["inspection", "r1"] } as never)).toBe(false);
  });

  it("says why it could not and lets you try again", async () => {
    show([lacks({ missing: "blocks", state: "failed", error: "the weights are of another run" })]);
    expect(await screen.findByRole("alert")).toHaveTextContent("Nothing was saved: the weights are of another run");
    expect(screen.getByText(/What each block of the network does with the images is missing/)).toBeInTheDocument();
    await vi.waitFor(() => expect(screen.getByRole("button", { name: "Work it out" })).toBeEnabled());
  });

  it("gives the reason of the server when the GPU is taken", async () => {
    show([lacks()], { posted: { detail: "The GPU is in use: wait for it to be free." }, status: 409 });
    const button = await screen.findByRole("button", { name: "Work it out" });
    await vi.waitFor(() => expect(button).toBeEnabled());
    await userEvent.click(button);
    expect(await screen.findByRole("alert")).toHaveTextContent("The GPU is in use");
  });

  it("does not let a read-only page start it", async () => {
    show([lacks()], { readOnly: true });
    expect(await screen.findByText(/read-only mode/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Work it out" })).toBeDisabled();
  });

  it.each([
    ["the run has it all", lacks({ missing: "nothing", possible: false }), true],
    ["the weights are gone", lacks({ possible: false }), true],
    ["only the blocks are missing and the page does not show them", lacks({ missing: "blocks" }), false],
    ["only the blocks were added and the page does not show them", lacks({ missing: "nothing", added: { epoch: 3, everything: false } }), false],
  ])("says nothing when %s", async (_, answer, blocks) => {
    const { api, container } = show([answer], { blocks });
    await vi.waitFor(() => expect(api.mock.calls.some(([u]) => u === "/api/runs/r1/inspection")).toBe(true));
    await new Promise((r) => setTimeout(r, 50));
    expect(container).toHaveTextContent("");
  });

  it("offers how it was before training, next to what was already added", async () => {
    show([lacks({ missing: "start", added: { epoch: 3, everything: true } })]);
    expect(await screen.findByText(/How the network saw the images before training is missing/)).toBeInTheDocument();
    expect(screen.getByText(/of epoch 3 only/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Work it out" })).toBeInTheDocument();
  });

  it("says apart that only the blocks were added", async () => {
    show([lacks({ missing: "nothing", added: { epoch: 3, everything: false } })]);
    expect(await screen.findByText(/What each block does is known for epoch 3 only/)).toBeInTheDocument();
  });
});
