import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes, Providers, createQueryClient } from "../App";
import type { LiveBoard, LiveRun } from "../lib/api";
import { ThemeProvider } from "../lib/theme";
import { runRow } from "../test/fixtures";

const NOW = 1_800_000_000;

function item(over: Partial<LiveRun> = {}, run: Parameters<typeof runRow>[0] = {}): LiveRun {
  return {
    run: runRow({ id: "20122026_100000", title: "vit_small, AMP (20 Dec 10:00)", model: "vit_small_patch16_224", dataset: "medmnist_derma", state: "running", state_label: "Running", metric_name: "F1", best_val: 0.612, planned_epochs: 10, epochs_done: 2, ...run }),
    progress: { epoch: 3, epochs: 10, batch: 155, n_batches: 310 },
    best_epoch: 2, eta: null, started_at: NOW - 240, last_event_at: NOW - 3, ended_at: null,
    samples_per_s: 512.4, gpus: [{ name: "RTX 3060 Ti", util_pct: 97, mem_used_mb: 5120, mem_total_mb: 8192, power_w: 180, temp_c: 66 }],
    gpus_at: NOW - 5, warnings: 1, criticals: 0,
    last_alert: { level: "warning", code: "dataloader_bound", message: "The GPU waits for data", epoch: 1 },
    last_critical: null,
    job_id: "20122026_095950_aa11",
    ...over,
  };
}

const BOARD: LiveBoard = {
  now: NOW,
  active: [item()],
  ended: [item({ progress: null, ended_at: NOW - 3600, job_id: null }, { id: "20122026_080000", state: "failed", state_label: "Failed", tone: "error", best_val: null, duration_s: 300 })],
  jobs: [{ id: "20122026_100100_bb22", status: "running", started: NOW - 30, gpus: [0], strategy: "single", config: "configs/x.yaml", model: "vit_tiny_patch16_224", command_short: "paravit train", exit_code: null, run_id: null }],
  recent_hours: 12,
  remotes: [],
};

const REMOTE = {
  name: "verode", env: "verode", last_try: NOW - 10, last_ok: NOW - 10, ok: true, error: null, error_code: null,
  files_copied: 3, bytes: 2048, runs: [], clock_offset_s: -42, queue_at: NOW - 10,
  queue: [
    { id: "4711", name: "vit_base", state: "RUNNING", elapsed: "0:12:03", where: "nodo01" },
    { id: "4712", name: "vit_large", state: "PENDING", elapsed: "0:00", where: "Resources" },
  ],
};

function mockApi(routes: Record<string, unknown>) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) =>
      url in routes ? new Response(JSON.stringify(routes[url]), { status: 200 }) : new Response(JSON.stringify({ detail: "not found" }), { status: 404 }),
    ),
  );
}

function renderAt(path: string) {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 10_000, refetchOnWindowFocus: false } });
  return render(
    <ThemeProvider>
      <Providers client={client}>
        <MemoryRouter initialEntries={[path]}>
          <AppRoutes />
        </MemoryRouter>
      </Providers>
    </ThemeProvider>,
  );
}

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  localStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

describe("Live", () => {
  it("shows each run training with its progress, figures, GPUs and latest alert", async () => {
    mockApi({ "/api/live": BOARD });
    renderAt("/live");
    const training = (await screen.findByRole("heading", { name: "Training" })).closest("section")!;
    const link = within(training).getByRole("link", { name: "ViT-S/16 on DermaMNIST" });
    expect(link).toHaveAttribute("href", "/runs/20122026_100000/console");
    const block = link.closest("li")!;
    expect(within(block).getByRole("link", { name: "Job" })).toHaveAttribute("href", "/launch/jobs/20122026_095950_aa11");
    expect(within(block).getByText("epoch 3 of 10, batch 155 of 310")).toBeInTheDocument();
    expect(within(block).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "25");
    expect(within(block).getByText("4 min")).toBeInTheDocument();
    expect(within(block).getByText("0.612")).toBeInTheDocument();
    expect(within(block).getByText("512")).toBeInTheDocument();
    expect(within(block).queryByText("per process")).not.toBeInTheDocument();
    expect(within(block).getByText("3 s ago")).toBeInTheDocument();
    expect(within(block).getByText("0 critical, 1 warnings")).toBeInTheDocument();
    expect(within(block).getByText("97 %, 5 / 8 GiB, 66 °C, 180 W")).toBeInTheDocument();
    expect(within(block).getByText("The GPU waits for data")).toBeInTheDocument();
  });

  it("says the rate is that of one process for the strategies with one process per GPU", async () => {
    mockApi({ "/api/live": { ...BOARD, active: [item({}, { mode: "ddp" })] } });
    renderAt("/live");
    expect(await screen.findByText("per process")).toBeInTheDocument();
  });

  it("lists the jobs still starting and the runs that ended", async () => {
    mockApi({ "/api/live": BOARD });
    renderAt("/live");
    const jobs = (await screen.findByRole("heading", { name: "Jobs without a run" })).closest("section")!;
    expect(within(jobs).getByRole("link", { name: "20122026_100100_bb22" })).toHaveAttribute("href", "/launch/jobs/20122026_100100_bb22");
    expect(within(jobs).getByText("Starting")).toBeInTheDocument();
    const ended = screen.getByRole("heading", { name: "Ended recently" }).closest("section")!;
    expect(within(ended).getByText("Runs that ended in the last 12 hours.")).toBeInTheDocument();
    const row = within(ended).getAllByRole("row")[1]!;
    expect(within(row).getByRole("link", { name: "ViT-S/16 on DermaMNIST" })).toHaveAttribute("href", "/runs/20122026_080000");
    expect(within(row).getByText("Failed")).toBeInTheDocument();
    expect(within(row).getByText("5 min")).toBeInTheDocument();
  });

  it("says when nothing trains and links to Launch", async () => {
    mockApi({ "/api/live": { ...BOARD, active: [], jobs: [], ended: [] } });
    renderAt("/live");
    expect(await screen.findByText("Nothing is training right now.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Launch a run" })).toHaveAttribute("href", "/launch");
    expect(screen.getByText("No run ended in that time.")).toBeInTheDocument();
  });

  it("shows how many runs train beside Live in the header, on any page", async () => {
    mockApi({ "/api/live": BOARD, "/api/runs": [], "/api/runs/best": [] });
    renderAt("/runs");
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(await within(nav).findByText("2 training now")).toBeInTheDocument();
  });

  it("turns notifications on after the browser allows them, and remembers it", async () => {
    const shown: string[] = [];
    class FakeNotification {
      static permission: NotificationPermission = "default";
      static requestPermission = vi.fn(async () => {
        FakeNotification.permission = "granted";
        return "granted" as NotificationPermission;
      });
      onclick: (() => void) | null = null;
      constructor(title: string) {
        shown.push(title);
      }
      close() {}
    }
    vi.stubGlobal("Notification", FakeNotification);
    mockApi({ "/api/live": BOARD });
    renderAt("/live");
    const button = await screen.findByRole("button", { name: "Notify me" });
    expect(button).toHaveAttribute("aria-pressed", "false");
    await userEvent.click(button);
    expect(FakeNotification.requestPermission).toHaveBeenCalledOnce();
    expect(await screen.findByRole("button", { name: "Notifications on" })).toHaveAttribute("aria-pressed", "true");
    expect(shown).toEqual(["ParaViT-Lab notifications on"]);
    expect(localStorage.getItem("paravit.ui.live.notify")).toBe("1");
  });

  it("explains when the browser blocks notifications", async () => {
    vi.stubGlobal("Notification", class {
      static permission = "denied";
      static requestPermission = vi.fn();
    });
    mockApi({ "/api/live": BOARD });
    renderAt("/live");
    expect(await screen.findByRole("button", { name: "Notify me" })).toBeDisabled();
    expect(screen.getByText(/blocks notifications for this site/)).toBeInTheDocument();
  });

  it("has no section about remote clusters when none is configured", async () => {
    mockApi({ "/api/live": BOARD });
    renderAt("/live");
    await screen.findByRole("heading", { name: "Training" });
    expect(screen.queryByRole("heading", { name: "Remote clusters" })).not.toBeInTheDocument();
  });

  it("shows how fresh a remote's logs are, its clock offset and its queue", async () => {
    mockApi({ "/api/live": { ...BOARD, remotes: [REMOTE] } });
    renderAt("/live");
    const section = (await screen.findByRole("heading", { name: "Remote clusters" })).closest("section")!;
    expect(within(section).getByText("Last sync 10 s ago")).toBeInTheDocument();
    expect(within(section).getByText("Up to date")).toBeInTheDocument();
    expect(within(section).getByText("Cluster clock -42 s from this one")).toBeInTheDocument();
    const rows = within(section).getAllByRole("row");
    expect(within(rows[1]!).getByText("Running")).toBeInTheDocument();
    expect(within(rows[1]!).getByText("nodo01")).toBeInTheDocument();
    expect(within(rows[2]!).getByText("Pending")).toBeInTheDocument();
    expect(within(rows[2]!).getByText("Resources")).toBeInTheDocument();
    expect(within(section).queryByText(/--every 30/)).not.toBeInTheDocument();
  });

  it("warns, with the command to relaunch it, when a sync fails or is old", async () => {
    const failed = { ...REMOTE, ok: false, error: "x", error_code: "no_connection", last_ok: NOW - 900, queue: null };
    mockApi({ "/api/live": { ...BOARD, remotes: [failed] } });
    renderAt("/live");
    const section = (await screen.findByRole("heading", { name: "Remote clusters" })).closest("section")!;
    expect(within(section).getByText("Failing")).toBeInTheDocument();
    expect(within(section).getByText(/no SSH connection/)).toBeInTheDocument();
    expect(within(section).getByText("paravit sync --machine verode --host <user@host> --every 30")).toBeInTheDocument();
    expect(within(section).getByText("Queue not available.")).toBeInTheDocument();
  });
});
