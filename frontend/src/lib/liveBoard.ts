// What the page Live shows and what it warns about (pure: no React, no browser API).
import { t } from "../i18n";
import type { JobRow, LiveBoard, LiveRun, RemoteSync } from "./api";
import { runHeading } from "./names";
import { fmtMetric } from "./utils";

/** How often the header asks the server while nothing trains (a new run shows up within this). */
export const IDLE_MS = 15_000;

/** A run that is training (or has written its first events and not yet an epoch). */
export function isTraining(item: LiveRun): boolean {
  return item.run.state === "running" || item.run.state === "waiting";
}

/** How many runs are training plus the web jobs still starting: the number beside "Live". */
export function liveCount(board: LiveBoard | undefined): number {
  if (!board) return 0;
  return board.active.filter(isTraining).length + board.jobs.filter((j) => j.status === "running").length;
}

/** Fraction of the run done (0..1): the epoch in progress counts by its batches when the batch
 * monitor reports them; else the epochs finished. Null when the plan is unknown. */
export function runFraction(item: LiveRun): number | null {
  const p = item.progress;
  if (p?.epoch != null && p.epochs) {
    const inEpoch = p.batch != null && p.n_batches ? Math.min(1, p.batch / p.n_batches) : 0;
    return Math.min(1, Math.max(0, (p.epoch - 1 + inEpoch) / p.epochs));
  }
  const total = item.run.planned_epochs;
  return total ? Math.min(1, item.run.epochs_done / total) : null;
}

/** Seconds from ``then`` to ``now`` (both Unix seconds), never negative; null without ``then``. */
export function secondsSince(then: number | null | undefined, now: number): number | null {
  return then == null ? null : Math.max(0, now - then);
}

/** One browser notification. ``tag`` stops the same notice from showing twice. */
export type Notice = { tag: string; title: string; body: string; path: string };

function name(item: LiveRun): string {
  return runHeading(item.run.model, item.run.dataset);
}

function bestText(item: LiveRun): string {
  return item.run.best_val != null
    ? t("live.notice.best", { metric: item.run.metric_name, value: fmtMetric(item.run.best_val) })
    : "";
}

const END_TITLE = { failed: "live.notice.failed", interrupted: "live.notice.stopped" } as const;

function endNotice(item: LiveRun): Notice {
  const key = END_TITLE[item.run.state as keyof typeof END_TITLE] ?? "live.notice.ended";
  return {
    tag: `end:${item.run.id}`,
    title: t(key, { name: name(item) }),
    body: [item.run.state_label, bestText(item)].filter(Boolean).join(". "),
    path: `/runs/${item.run.id}`,
  };
}

function jobNotice(job: JobRow): Notice {
  // A negative exit code is a signal: the Stop button (-9) or another kill, not a crash of the code.
  const stopped = job.exit_code != null && job.exit_code < 0;
  return {
    tag: `job:${job.id}`,
    title: t(stopped ? "live.notice.jobStopped" : "live.notice.jobFailed"),
    body: t("live.notice.jobBody", { model: job.model ?? job.config, code: job.exit_code ?? "?" }),
    path: `/launch/jobs/${job.id}`,
  };
}

/** What changed from ``prev`` to ``next`` that the reader wants to hear of: a run that ended
 * (finished, stopped early, failed or stopped by hand), one that went silent, a new critical alert
 * and a web job that failed before its run started. Nothing on the first answer (``prev``
 * undefined): opening the page does not replay what already happened. */
export function noticesBetween(prev: LiveBoard | undefined, next: LiveBoard): Notice[] {
  if (!prev) return [];
  const out: Notice[] = [];
  const before = new Map(prev.active.map((i) => [i.run.id, i]));
  const ended = new Map(next.ended.map((i) => [i.run.id, i]));
  const wasEnded = new Set(prev.ended.map((i) => i.run.id));
  const after = new Map(next.active.map((i) => [i.run.id, i]));
  for (const [id, old] of before) {
    const done = ended.get(id);
    if (done) {
      if (!wasEnded.has(id)) out.push(endNotice(done));
    } else {
      const now = after.get(id);
      if (now && isTraining(old) && now.run.state === "stalled")
        out.push({
          tag: `silent:${id}`,
          title: t("live.notice.silent", { name: name(now) }),
          body: t("live.notice.silentBody"),
          path: `/runs/${id}/console`,
        });
    }
  }
  for (const item of next.active) {
    const old = before.get(item.run.id);
    if (item.criticals > (old?.criticals ?? 0) && item.last_critical)
      out.push({
        tag: `alert:${item.run.id}:${item.criticals}`,
        title: t("live.notice.critical", { name: name(item) }),
        body: item.last_critical.message,
        path: `/runs/${item.run.id}/console`,
      });
  }
  const running = new Set(prev.jobs.filter((j) => j.status === "running").map((j) => j.id));
  for (const job of next.jobs) if (running.has(job.id) && job.status === "failed") out.push(jobNotice(job));
  return out;
}

/** A remote with no good sync for this long is flagged (``paravit sync --every`` runs far more often). */
export const REMOTE_STALE_S = 300;

export type RemoteHealth = "ok" | "failed" | "stale" | "never";

/** How a remote cluster's sync stands: the latest attempt failed, the last good one is too old, or
 * it never worked. A failed attempt wins over an old one: it says why. */
export function remoteHealth(r: RemoteSync, now: number): RemoteHealth {
  if (r.last_ok == null) return r.ok ? "stale" : "never";
  if (!r.ok) return "failed";
  return now - r.last_ok > REMOTE_STALE_S ? "stale" : "ok";
}
