import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { RouterProvider, createMemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { ThemeProvider } from "../lib/theme";
import { runDetail, runRow } from "../test/fixtures";

vi.mock("../components/EChart", () => ({ EChart: () => <div /> }));

const ROWS = [
  runRow({ id: "r1", title: "a (2 Dec 10:00)", dataset: "panda", user_note: "note of r1", started_at: "2026-12-02T10:00:00" }),
  runRow({ id: "r0", title: "b (1 Dec 10:00)", dataset: "medmnist_breast", user_note: "note of r0", started_at: "2026-12-01T10:00:00" }),
];
const detail = (id: string) => ({ ...runDetail(), run: ROWS.find((r) => r.id === id)! });
const posts: string[] = [];

function app(at: string[], more: Record<string, unknown> = {}) {
  const routes: Record<string, unknown> = {
    "/api/runs": ROWS,
    "/api/runs/best": [],
    "/api/notes": { problem: null, detail: "" },
    "/api/launch/options": { read_only: false, write_locked: false },
    "/api/runs/r1": detail("r1"),
    "/api/runs/r1/changes": { base_id: "r0", base_title: "the one before", same_model: true, compared: 3, settings: [], environment: [] },
    ...more,
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const path = new URL(url, "http://localhost").pathname;
      if (init?.method === "POST") posts.push(path);
      return path in routes ? new Response(JSON.stringify(routes[path])) : new Response("{}", { status: 404 });
    }),
  );
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 10_000 } });
  client.setQueryData(["run", "r0"], detail("r0"));
  const router = createMemoryRouter([{ path: "*", element: <AppRoutes /> }], { initialEntries: at, initialIndex: at.length - 1 });
  render(
    <ThemeProvider>
      <Providers client={client}>
        <RouterProvider router={router} />
      </Providers>
    </ThemeProvider>,
  );
  return router;
}

beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })));
afterEach(() => {
  vi.unstubAllGlobals();
  posts.length = 0;
});

describe("the filter of Runs is the one in the address", () => {
  it("is cleared by the menu and follows links and Back", async () => {
    const router = app(["/runs?q=uno", "/runs?dataset=panda"]);
    await screen.findByText("1 of 2 runs");
    await act(() => router.navigate("/runs?dataset=medmnist_breast"));
    await waitFor(() => expect(screen.getByLabelText("Dataset")).toHaveValue("medmnist_breast"));
    await userEvent.click(screen.getAllByRole("link", { name: "Runs" })[0]!);
    await waitFor(() => expect(screen.getByLabelText("Dataset")).toHaveValue(""));
    expect(router.state.location.search).toBe("");
    await act(() => router.navigate(-3));
    await waitFor(() => expect(screen.getByRole("searchbox")).toHaveValue("uno"));
    expect(router.state.location.search).toBe("?q=uno");
  });

  it("takes what is typed letter by letter", async () => {
    const router = app(["/runs"]);
    await userEvent.type(await screen.findByRole("searchbox"), "note of r1");
    expect(screen.getByRole("searchbox")).toHaveValue("note of r1");
    await waitFor(() => expect(router.state.location.search).toBe("?q=note+of+r1"));
    expect(await screen.findByText("1 of 2 runs")).toBeInTheDocument();
  });
});

describe("leaving with a note that is not saved", () => {
  const leave = async (routes?: Record<string, unknown>) => {
    const router = app(["/runs/r1"], routes);
    const edit = await screen.findByRole("button", { name: "Edit the note" });
    await waitFor(() => expect(edit).toBeEnabled());
    await userEvent.click(edit);
    await userEvent.type(screen.getByLabelText("Note"), " and more");
    await userEvent.click(await screen.findByRole("link", { name: "the one before" }));
    expect(await screen.findByRole("dialog", { name: "The note is not saved" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/runs/r1");
    return router;
  };

  it("stays with what was typed", async () => {
    const router = await leave();
    await userEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByLabelText("Note")).toHaveValue("note of r1 and more");
    expect(router.state.location.pathname).toBe("/runs/r1");
  });

  it("leaves without saving, and the text does not follow to the other run", async () => {
    const router = await leave();
    await userEvent.click(screen.getByRole("button", { name: "Leave without saving" }));
    expect(await screen.findByText("note of r0")).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/runs/r0");
    expect(screen.queryByRole("button", { name: "Save" })).toBeNull();
    expect(posts).toEqual([]);
  });

  it("saves and goes on to where it was going", async () => {
    const router = await leave({ "/api/runs/r1/note": { text: "note of r1 and more", tags: [] } });
    await userEvent.click(screen.getByRole("button", { name: "Save and leave" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/runs/r0"));
    expect(posts).toEqual(["/api/runs/r1/note"]);
  });

  it("stays, with the reason, when it could not be saved", async () => {
    const router = await leave();
    await userEvent.click(screen.getByRole("button", { name: "Save and leave" }));
    expect(await within(screen.getByRole("form", { name: "Your note" })).findByRole("alert")).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());   // it closes a moment after the alert
    expect(screen.getByLabelText("Note")).toHaveValue("note of r1 and more");
    expect(router.state.location.pathname).toBe("/runs/r1");
  });

  it("asks nothing when nothing was changed, nor when only the filter in the address does", async () => {
    const router = app(["/runs/r1"]);
    const edit = await screen.findByRole("button", { name: "Edit the note" });
    await waitFor(() => expect(edit).toBeEnabled());
    await userEvent.click(edit);
    await userEvent.type(screen.getByLabelText("Note"), "x");
    await act(() => router.navigate("/runs/r1?epoch=2"));
    expect(screen.queryByRole("dialog")).toBeNull();
    await userEvent.type(screen.getByLabelText("Note"), "{Backspace}");
    await userEvent.click(await screen.findByRole("link", { name: "the one before" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/runs/r0"));
  });
});
