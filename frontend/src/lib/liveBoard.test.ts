import { describe, expect, it } from "vitest";
import type { JobRow, LiveBoard, LiveRun, RemoteSync } from "./api";
import { liveCount, noticesBetween, REMOTE_STALE_S, remoteHealth, runFraction, secondsSince } from "./liveBoard";
import { runRow } from "../test/fixtures";

function item(over: Partial<LiveRun> = {}, run: Parameters<typeof runRow>[0] = {}): LiveRun {
  return {
    run: runRow({ id: "r1", state: "running", state_label: "Running", planned_epochs: 4, epochs_done: 1, ...run }),
    progress: null, best_epoch: null, eta: null, started_at: 1000, last_event_at: 1100, ended_at: null,
    samples_per_s: null, gpus: [], gpus_at: null, warnings: 0, criticals: 0, last_alert: null, last_critical: null, job_id: null,
    ...over,
  };
}

function job(over: Partial<JobRow> = {}): JobRow {
  return { id: "20122026_100000_ab12", status: "running", started: 1000, gpus: [0], strategy: "single", config: "configs/x.yaml", model: "vit_tiny_patch16_224", command_short: "paravit train", exit_code: null, run_id: null, ...over };
}

function board(over: Partial<LiveBoard> = {}): LiveBoard {
  return { now: 2000, active: [], ended: [], jobs: [], recent_hours: 12, remotes: [], ...over };
}

describe("live board", () => {
  it("counts the runs training and the jobs starting, not the silent runs", () => {
    const b = board({ active: [item(), item({}, { id: "r2", state: "stalled" }), item({}, { id: "r3", state: "waiting" })], jobs: [job(), job({ id: "x", status: "failed" })] });
    expect(liveCount(b)).toBe(3);
    expect(liveCount(undefined)).toBe(0);
  });

  it("counts the epoch in progress by its batches, else by the epochs done", () => {
    expect(runFraction(item({ progress: { epoch: 2, epochs: 4, batch: 50, n_batches: 100 } }))).toBeCloseTo(0.375);
    expect(runFraction(item({ progress: { epoch: 3, epochs: 4, batch: null, n_batches: null } }))).toBeCloseTo(0.5);
    expect(runFraction(item())).toBeCloseTo(0.25);
    expect(runFraction(item({}, { planned_epochs: null }))).toBeNull();
  });

  it("measures ages without going negative", () => {
    expect(secondsSince(90, 100)).toBe(10);
    expect(secondsSince(110, 100)).toBe(0);
    expect(secondsSince(null, 100)).toBeNull();
  });
});

describe("notices", () => {
  it("say nothing on the first answer", () => {
    expect(noticesBetween(undefined, board({ ended: [item({}, { state: "failed" })] }))).toEqual([]);
  });

  it("tell when a run ends, with its state and best value, and only once", () => {
    const before = board({ active: [item()] });
    const after = board({ ended: [item({ ended_at: 1900 }, { state: "completed", state_label: "Finished", best_val: 0.9123 })] });
    const out = noticesBetween(before, after);
    expect(out).toEqual([{ tag: "end:r1", title: "Run ended: ViT-Ti/16 on BreastMNIST", body: "Finished. Best AUC 0.912", path: "/runs/r1" }]);
    expect(noticesBetween(after, after)).toEqual([]);
  });

  it("tell a failed run from one stopped by hand", () => {
    const out = noticesBetween(board({ active: [item()] }), board({ ended: [item({}, { state: "failed", state_label: "Failed", best_val: null })] }));
    expect(out[0]?.title).toBe("Run failed: ViT-Ti/16 on BreastMNIST");
    expect(out[0]?.body).toBe("Failed");
    const stopped = noticesBetween(board({ active: [item()] }), board({ ended: [item({}, { state: "interrupted", state_label: "Interrupted" })] }));
    expect(stopped[0]?.title).toBe("Run stopped: ViT-Ti/16 on BreastMNIST");
  });

  it("tell when a training run goes silent, not again while it stays silent", () => {
    const silent = board({ active: [item({}, { state: "stalled" })] });
    const out = noticesBetween(board({ active: [item()] }), silent);
    expect(out.map((n) => [n.tag, n.path])).toEqual([["silent:r1", "/runs/r1/console"]]);
    expect(noticesBetween(silent, silent)).toEqual([]);
  });

  it("tell each new critical alert, not the warnings", () => {
    const alert = { level: "critical", code: "nan_loss", message: "The loss is NaN", epoch: 2 };
    const before = board({ active: [item({ warnings: 1 })] });
    const after = board({ active: [item({ warnings: 2, criticals: 1, last_alert: alert, last_critical: alert })] });
    expect(noticesBetween(before, after)).toEqual([{ tag: "alert:r1:1", title: "Critical alert: ViT-Ti/16 on BreastMNIST", body: "The loss is NaN", path: "/runs/r1/console" }]);
    expect(noticesBetween(after, after)).toEqual([]);
    const warn = board({ active: [item({ warnings: 3, criticals: 1, last_alert: { ...alert, level: "warning" }, last_critical: alert })] });
    expect(noticesBetween(after, warn)).toEqual([]);
  });

  it("tell a critical alert followed by a warning before the next answer", () => {
    const alert = { level: "critical", code: "nan_loss", message: "The loss is NaN", epoch: 2 };
    const after = board({ active: [item({ warnings: 1, criticals: 1, last_alert: { level: "warning", code: "gpu_temp_high", message: "hot", epoch: 2 }, last_critical: alert })] });
    expect(noticesBetween(board({ active: [item()] }), after).map((n) => n.body)).toEqual(["The loss is NaN"]);
  });

  it("tell when a web job fails before its run starts", () => {
    const out = noticesBetween(board({ jobs: [job()] }), board({ jobs: [job({ status: "failed", exit_code: 1 })] }));
    expect(out).toEqual([{ tag: "job:20122026_100000_ab12", title: "Job failed before training", body: "vit_tiny_patch16_224, exit code 1. Open the job to read its output.", path: "/launch/jobs/20122026_100000_ab12" }]);
    const stopped = noticesBetween(board({ jobs: [job()] }), board({ jobs: [job({ status: "failed", exit_code: -9 })] }));
    expect(stopped[0]?.title).toBe("Job stopped before training");
  });
});

describe("remoteHealth", () => {
  const base = { name: "v", env: "v", ok: true, last_ok: 1000, last_try: 1000, files_copied: 0, bytes: 0, runs: [], error: null, queue: null } as RemoteSync;
  it("is ok within five minutes of a good sync", () => {
    expect(remoteHealth(base, 1000 + REMOTE_STALE_S)).toBe("ok");
    expect(remoteHealth(base, 1000 + REMOTE_STALE_S + 1)).toBe("stale");
  });
  it("puts a failed attempt before an old sync, and never-synced apart", () => {
    expect(remoteHealth({ ...base, ok: false }, 1010)).toBe("failed");
    expect(remoteHealth({ ...base, ok: false, last_ok: null }, 1010)).toBe("never");
  });
});
