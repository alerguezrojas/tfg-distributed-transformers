import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import { setCurrentLang } from "../i18n";
import type { DiskRun, DiskView } from "../lib/api";
import { ThemeProvider } from "../lib/theme";
import { launchOptions } from "../test/launchFixtures";

function run(id: string, extra: Partial<DiskRun> = {}): DiskRun {
  return {
    id,
    title: `ViT ${id}`,
    dataset: "panda",
    env: "local",
    state: "completed",
    state_label: "Completed",
    epochs_done: 30,
    planned_epochs: 30,
    leftovers: [],
    logs_bytes: 5e6,
    checkpoints_bytes: 7e8,
    total_bytes: 7.05e8,
    shared_bytes: 0,
    freeable_bytes: 7e8,
    files: [
      { name: "best.pt", size: 350_000_000 },
      { name: "last.pt", size: 350_000_000 },
    ],
    blocked: null,
    ...extra,
  };
}

const view = (runs: DiskRun[]): DiskView => ({
  logs_bytes: 1.1e9,
  checkpoints_bytes: 72e9,
  total_bytes: 73.1e9,
  other_logs_bytes: 8e6,
  runs,
  unassigned: [{ folder: "checkpoints/runs/old", files: 12, bytes: 2.9e9 }],
  filesystems: [{ paths: ["logs", "checkpoints/verode"], free_bytes: 13e9, total_bytes: 63e9 }],
});

const RUNS = [
  run("a"),
  run("b", { logs_bytes: 9e8, checkpoints_bytes: 0, total_bytes: 9e8, shared_bytes: 4e8, files: [] }),
  run("c", { logs_bytes: 12_288, total_bytes: 1e6, blocked: "running" }),
];

let posts: { url: string; init: RequestInit }[] = [];
let gets: string[] = [];

function mockApi({ runs = RUNS, options = launchOptions(), freed = 0, answer }: { runs?: DiskRun[]; options?: unknown; freed?: number; answer?: () => Response | Promise<Response> } = {}) {
  posts = [];
  gets = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init?: RequestInit) => {
      const path = new URL(input, "http://localhost").pathname;
      if (init?.method === "POST") {
        posts.push({ url: path, init });
        return answer?.() ?? new Response(JSON.stringify({ freed_bytes: 7e8 }), { status: 200 });
      }
      gets.push(path);
      const routes: Record<string, unknown> = {
        "/api/disk": view(runs),
        "/api/disk/compact": { freed_bytes: freed },
        "/api/launch/options": options,
      };
      return new Response(JSON.stringify(routes[path] ?? []), { status: 200 });
    }),
  );
}

function open() {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, refetchOnWindowFocus: false } });
  return render(
    <ThemeProvider>
      <Providers client={client}>
        <MemoryRouter initialEntries={["/disk"]}>
          <AppRoutes />
        </MemoryRouter>
      </Providers>
    </ThemeProvider>,
  );
}

const names = () =>
  within(screen.getAllByRole("table")[0]!)
    .getAllByRole("link")
    .map((a) => a.textContent);

beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false })));
afterEach(() => {
  vi.unstubAllGlobals();
  setCurrentLang("en");
});

describe("Disk page", () => {
  it("shows the totals, the free space and the runs by size", async () => {
    mockApi({ freed: 2e8 });
    open();
    expect(await screen.findByText(/73\.1 GB in total: 1\.1 GB of logs and 72 GB of checkpoints, 2\.9 GB of them with no identified run/)).toBeInTheDocument();
    expect(screen.getByText("13 GB free of 63 GB on the disk of logs, checkpoints/verode.")).toBeInTheDocument();
    expect(await screen.findByText(/paravit compact would free 200 MB/)).toBeInTheDocument();
    expect(names()).toEqual(["ViT b", "ViT a", "ViT c"]);
    expect(screen.getByRole("link", { name: "ViT a" })).toHaveAttribute("href", "/runs/a");
    expect(screen.getByText("400 MB shared")).toBeInTheDocument();
    expect(screen.getByText("12 KB")).toBeInTheDocument();
    expect(screen.getByText("checkpoints/runs/old")).toBeInTheDocument();
  });

  it("sorts by each size, both ways", async () => {
    mockApi();
    open();
    await userEvent.click(await screen.findByRole("button", { name: "Checkpoints" }));
    expect(names()).toEqual(["ViT a", "ViT c", "ViT b"]);
    await userEvent.click(screen.getByRole("button", { name: "Checkpoints" }));
    expect(names()[0]).toBe("ViT b");
  });

  it("disables the button of a run in progress and says why", async () => {
    mockApi();
    open();
    expect(await screen.findByRole("button", { name: "Delete the checkpoints of ViT c" })).toBeDisabled();
    expect(screen.getByText("In progress")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Delete the checkpoints of ViT a" })).toBeEnabled());
    expect(screen.queryByRole("button", { name: "Delete the checkpoints of ViT b" })).not.toBeInTheDocument();
  });

  it("keeps the buttons, disabled, in read-only mode", async () => {
    mockApi({ options: launchOptions({ read_only: true }) });
    open();
    expect(await screen.findByText("The web is in read-only mode: checkpoints cannot be deleted.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Delete the checkpoints of ViT a" })).toBeDisabled();
  });

  it("asks before deleting and sends the files that were shown", async () => {
    mockApi();
    open();
    const button = await screen.findByRole("button", { name: "Delete the checkpoints of ViT a" });
    await waitFor(() => expect(button).toBeEnabled());
    await userEvent.click(button);
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText(/can no longer be resumed, evaluated or used to predict/)).toBeInTheDocument();
    expect(within(dialog).getByText("best.pt")).toBeInTheDocument();
    await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(posts).toEqual([]);

    await userEvent.click(button);
    await userEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Delete for good" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Checkpoints of ViT a deleted: 700 MB freed.");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(posts[0]!.url).toBe("/api/disk/checkpoints/delete");
    expect((posts[0]!.init.headers as Record<string, string>)["X-Paravit-Action"]).toBe("disk-delete");
    expect(JSON.parse(posts[0]!.init.body as string)).toEqual({ run_id: "a", files: RUNS[0]!.files });
  });

  it("says why the server refused and does not send it again", async () => {
    mockApi({ answer: () => new Response(JSON.stringify({ detail: "They changed." }), { status: 409 }) });
    open();
    const button = await screen.findByRole("button", { name: "Delete the checkpoints of ViT a" });
    await waitFor(() => expect(button).toBeEnabled());
    await userEvent.click(button);
    const dialog = screen.getByRole("dialog");
    await userEvent.click(within(dialog).getByRole("button", { name: "Delete for good" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("They changed.");
    expect(within(dialog).getByRole("button", { name: "Delete for good" })).toBeDisabled();
  });

  it("says in the row and in the dialog that a run was left halfway", async () => {
    const halfway = run("d", { epochs_done: 5, leftovers: [{ name: "last.pt.tmp", size: 2e8 }] });
    mockApi({ runs: [halfway, run("e", { state: "failed", state_label: "Failed" })] });
    open();
    expect(await screen.findByText("local, Completed, epoch 5 of 30")).toBeInTheDocument();
    expect(screen.getByText(/last\.pt\.tmp \(200 MB\), a write cut halfway/)).toBeInTheDocument();
    const button = screen.getByRole("button", { name: "Delete the checkpoints of ViT d" });
    await waitFor(() => expect(button).toBeEnabled());
    await userEvent.click(button);
    expect(within(screen.getByRole("dialog")).getByText("It stopped at epoch 5 of 30: without last.pt it cannot be continued.")).toBeInTheDocument();
    await userEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Cancel" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete the checkpoints of ViT e" }));
    expect(within(screen.getByRole("dialog")).getByText("It did not finish well (Failed): without last.pt it cannot be continued.")).toBeInTheDocument();
  });

  it("cannot be left while it deletes, and does not measure the compaction again", async () => {
    let finish: (r: Response) => void = () => {};
    mockApi({ answer: () => new Promise<Response>((done) => (finish = done)) });
    open();
    const button = await screen.findByRole("button", { name: "Delete the checkpoints of ViT a" });
    await waitFor(() => expect(button).toBeEnabled());
    await userEvent.click(button);
    const dialog = screen.getByRole("dialog");
    // Escape in the same instant as the click, before anything is drawn again.
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete for good" }));
    expect(fireEvent.keyDown(document.body, { key: "Escape" })).toBe(false);
    fireEvent(dialog, new Event("cancel", { cancelable: true }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await waitFor(() => expect(within(dialog).getByRole("button", { name: "Cancel" })).toBeDisabled());
    expect(fireEvent.keyDown(document.body, { key: "Escape" })).toBe(false);       // prevented
    fireEvent(dialog, new Event("cancel", { cancelable: true }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    finish(new Response(JSON.stringify({ freed_bytes: 7e8 }), { status: 200 }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(gets.filter((p) => p === "/api/disk")).toHaveLength(2));
    expect(gets.filter((p) => p === "/api/disk/compact")).toHaveLength(1);
  });

  it("is in Spanish too", async () => {
    setCurrentLang("es");
    mockApi();
    open();
    expect(await screen.findByRole("heading", { level: 1, name: "Espacio" })).toBeInTheDocument();
    expect(await screen.findByText("Sin run identificado")).toBeInTheDocument();
  });
});
