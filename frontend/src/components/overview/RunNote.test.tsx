import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { RouterProvider, createMemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Providers, createQueryClient } from "../../App";
import type { RunChanges, RunRow } from "../../lib/api";
import { runRow } from "../../test/fixtures";
import { ChangesSection } from "./ChangesSection";
import { RunNote } from "./RunNote";

const OPEN = { read_only: false, write_locked: false };

const routed = (node: React.ReactNode) => <RouterProvider router={createMemoryRouter([{ path: "*", element: node }])} />;

function setup(node: React.ReactNode, routes: Record<string, unknown>, runs: RunRow[] = []) {
  const fetch = vi.fn(async (...[input]: [string, RequestInit?]) => {
    const hit = routes[new URL(input, "http://localhost").pathname];
    return new Response(JSON.stringify(hit ?? { detail: "Disk full" }), { status: hit ? 200 : 507 });
  });
  vi.stubGlobal("fetch", fetch);
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false } });
  client.setQueryData(["runs"], runs);
  render(
    <Providers client={client}>
      {routed(node)}
    </Providers>,
  );
  return fetch;
}

afterEach(() => vi.unstubAllGlobals());

describe("the note of a run", () => {
  it("is written with its tags, offering the ones in use", async () => {
    const fetch = setup(<RunNote run={runRow({ id: "r1" })} />, { "/api/launch/options": OPEN, "/api/runs/r1/note": { text: "", tags: [] } }, [runRow({ tags: ["bueno"] })]);
    const add = await screen.findByRole("button", { name: "Add a note" });
    await waitFor(() => expect(add).toBeEnabled());
    await userEvent.click(add);
    expect(screen.getByText("Already in use: bueno")).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Note"), "higher LR");
    await userEvent.type(screen.getByLabelText("Tags, separated by commas"), "bueno, #tutor,");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(screen.queryByRole("form")).not.toBeInTheDocument());
    const [, init] = fetch.mock.calls.find(([url]) => url === "/api/runs/r1/note")!;
    expect(JSON.parse(String(init!.body))).toEqual({ text: "higher LR", tags: ["bueno", "tutor"], seen: { text: "", tags: [] } });
    expect(init!.headers).toMatchObject({ "X-Paravit-Action": "note" });
  });

  it("keeps what was typed when it could not be saved, and says why", async () => {
    setup(<RunNote run={runRow({ id: "r1", user_note: "before", tags: ["a"] })} />, { "/api/launch/options": OPEN });
    const edit = await screen.findByRole("button", { name: "Edit the note" });
    await waitFor(() => expect(edit).toBeEnabled());
    await userEvent.click(edit);
    await userEvent.type(screen.getByLabelText("Note"), " and after");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Disk full");
    expect(screen.getByLabelText("Note")).toHaveValue("before and after");
  });

  it("shows what another tab saved before replacing it", async () => {
    const posts: unknown[] = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        posts.push((JSON.parse(String(init.body)) as { seen: unknown }).seen);
        return new Response(JSON.stringify(posts.length === 1 ? { detail: "Changed somewhere else" } : { text: "", tags: [] }), { status: posts.length === 1 ? 412 : 200 });
      }
      return new Response(JSON.stringify(url === "/api/runs/r1" ? { run: runRow({ id: "r1", user_note: "the other", tags: ["b"] }) } : url === "/api/notes" ? { problem: null, detail: "" } : OPEN));
    }));
    render(<Providers client={createQueryClient()}>{routed(<RunNote run={runRow({ id: "r1", user_note: "old", tags: [] })} />)}</Providers>);
    const edit = await screen.findByRole("button", { name: "Edit the note" });
    await waitFor(() => expect(edit).toBeEnabled());
    await userEvent.click(edit);
    await userEvent.type(screen.getByLabelText("Note"), " one");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("It is now: the other #b. Saving again replaces it with this one.")).toBeInTheDocument();
    expect(screen.getByLabelText("Note")).toHaveValue("old one");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(posts).toEqual([{ text: "old", tags: [] }, { text: "the other", tags: ["b"] }]));
  });

  it("says that the notes cannot be read instead of looking empty", async () => {
    setup(<RunNote run={runRow()} />, { "/api/launch/options": OPEN, "/api/notes": { problem: "damaged", detail: "run_notes.json cannot be read" } });
    expect(await screen.findByText("run_notes.json cannot be read")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add a note" })).toBeDisabled();
  });

  it("is shown but cannot be changed in read-only mode", async () => {
    setup(<RunNote run={runRow({ user_note: "mine", tags: ["a"] })} />, { "/api/launch/options": { ...OPEN, read_only: true } });
    expect(await screen.findByText("The web is in read-only mode.")).toBeInTheDocument();
    expect(screen.getByText("mine")).toBeInTheDocument();
    expect(screen.getByText("#a")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Edit the note" })).toBeDisabled();
  });
});

describe("what changed since the previous run", () => {
  const CHANGES: RunChanges = {
    base_id: "r0", base_title: "vit_tiny, AMP (1 Dec 10:00)", same_model: true, compared: 9,
    settings: [{ key: "training.lr", values: ["0.001", "0.003"], unset: [false, false] }, { key: "training.ema", values: [null, "0.9"], unset: [true, false] }],
    environment: [{ key: "gpu", values: ["Tesla T4", "RTX 3060 Ti"], unset: [false, false] }],
  };

  it("lists each setting before and now, with links to the run and to Compare", async () => {
    setup(<ChangesSection runId="r1" />, { "/api/runs/r1/changes": CHANGES });
    const row = (await screen.findByRole("rowheader", { name: "training.lr" })).closest("tr")!;
    expect(within(row).getAllByRole("cell").map((c) => c.textContent)).toEqual(["0.001", "0.003"]);
    expect(within(screen.getByRole("rowheader", { name: "training.ema" }).closest("tr")!).getByText("default")).toBeInTheDocument();
    expect(screen.getByRole("rowheader", { name: "GPU" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "vit_tiny, AMP (1 Dec 10:00)" })).toHaveAttribute("href", "/runs/r0");
    expect(screen.getByRole("link", { name: "Compare the two runs" }).getAttribute("href")).toMatch(/r0.*r1/);
  });

  it("says so when nothing changed, and is not drawn for a first run", async () => {
    setup(<ChangesSection runId="r1" />, { "/api/runs/r1/changes": { ...CHANGES, settings: [], environment: [] } });
    expect(await screen.findByText(/The recorded settings are the same/)).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("does not say that nothing changed when nothing was recorded, nor that the model is the same", async () => {
    setup(<ChangesSection runId="r1" />, { "/api/runs/r1/changes": { ...CHANGES, same_model: null, compared: 0, settings: [], environment: [] } });
    expect(await screen.findByText(/no settings recorded in both runs/)).toBeInTheDocument();
    expect(screen.getByText(/did not record its model/)).toBeInTheDocument();
    expect(screen.queryByText(/The recorded settings are the same/)).not.toBeInTheDocument();
  });
});
