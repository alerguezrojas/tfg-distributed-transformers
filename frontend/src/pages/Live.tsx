import { useState } from "react";
import { Link } from "react-router-dom";
import { useT, type TFunction } from "../i18n";
import type { MessageKey } from "../i18n/en";
import type { JobRow, LiveGpu, LiveRun, RemoteSync } from "../lib/api";
import { IDLE_MS, isTraining, REMOTE_STALE_S, remoteHealth, runFraction, secondsSince } from "../lib/liveBoard";
import { LIVE_MS, liveText } from "../lib/live";
import { NOTIFY_FLAG, notifyPermission, useLiveBoard, type NotifyPermission } from "../lib/liveHooks";
import { runHeading } from "../lib/names";
import { splitTitle } from "../lib/runs";
import { useStoredFlag } from "../lib/storedFlag";
import { fmtDateTime, fmtInt } from "../lib/format";
import { fmtDate, fmtDuration, fmtMetric, NO_VALUE } from "../lib/utils";
import { EmptyState, LevelIcon, PageTitle, Section, StatePill, TD, TH, toneOf, Toggle } from "../components/ui/primitives";

/** Everything running on this machine's logs: runs training or gone silent, web jobs still
 * starting and the runs that ended in the last hours, with browser notifications on request. */
export function LivePage() {
  const t = useT();
  const { data, error, isPending } = useLiveBoard();
  return (
    <main className="mx-auto flex max-w-[1320px] flex-col gap-9 px-4 py-6 md:px-6">
      <header className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
        <div className="flex max-w-prose flex-col gap-1.5">
          <PageTitle>{t("live.title")}</PageTitle>
          <p className="m-0 text-ink-2">{t("live.lead", { s: LIVE_MS / 1000, idle: IDLE_MS / 1000 })}</p>
        </div>
        <NotifyControl />
      </header>
      {isPending ? (
        <p className="m-0 text-ink-2">{t("common.loading")}</p>
      ) : error || !data ? (
        <EmptyState>{t("live.error")}</EmptyState>
      ) : (
        <>
          <Section title={t("live.training")} description={t("live.trainingLead")}>
            {data.active.length ? (
              <ul className="m-0 flex list-none flex-col p-0">
                {data.active.map((item) => (
                  <ActiveRun key={item.run.id} item={item} now={data.now} />
                ))}
              </ul>
            ) : (
              <EmptyState>
                {t("live.nothing")} <Link to="/launch">{t("live.launch")}</Link>
              </EmptyState>
            )}
          </Section>
          {data.jobs.length > 0 && (
            <Section title={t("live.jobs")} description={t("live.jobsLead")}>
              <Jobs jobs={data.jobs} now={data.now} />
            </Section>
          )}
          {(data.remotes ?? []).length > 0 && (
            <Section title={t("live.remotes")} description={t("live.remotesLead")}>
              <ul className="m-0 flex list-none flex-col gap-6 p-0">
                {(data.remotes ?? []).map((r) => (
                  <Remote key={r.name} remote={r} now={data.now} />
                ))}
              </ul>
            </Section>
          )}
          <Section title={t("live.ended")} description={t("live.endedLead", { h: data.recent_hours })}>
            {data.ended.length ? <Ended items={data.ended} /> : <p className="m-0 text-ui text-ink-2">{t("live.noneEnded")}</p>}
          </Section>
        </>
      )}
    </main>
  );
}

function NotifyControl() {
  const t = useT();
  const [on, setOn] = useStoredFlag(NOTIFY_FLAG, false);
  const [permission, setPermission] = useState<NotifyPermission>(notifyPermission);
  if (permission === "unsupported") return <p className="m-0 max-w-xs text-ui text-ink-2">{t("live.notify.unsupported")}</p>;
  const active = on && permission === "granted";
  const toggle = async () => {
    if (active) return setOn(false);
    const answer = permission === "granted" ? "granted" : await Notification.requestPermission();
    setPermission(answer);
    setOn(answer === "granted");
    if (answer === "granted") new Notification(t("live.notify.onTitle"), { body: t("live.notify.onBody"), tag: "paravit-notify-on" });
  };
  return (
    <div className="flex max-w-sm flex-col items-start gap-1.5">
      <Toggle on={active} onClick={() => void toggle()} disabled={permission === "denied"}>
        {t(active ? "live.notify.on" : "live.notify.off")}
      </Toggle>
      <p className="m-0 text-xs text-ink-2">{t(permission === "denied" ? "live.notify.denied" : "live.notify.help")}</p>
    </div>
  );
}

/** Strategies with one process per GPU: their batch and epoch rates are those of one process. */
const PER_PROCESS = new Set(["ddp", "fsdp", "heterogeneous"]);

function Fact({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-ink-2">{label}</dt>
      <dd className="m-0 text-ui font-medium tabular-nums">{value}</dd>
      {sub && <dd className="m-0 text-xs text-ink-2">{sub}</dd>}
    </div>
  );
}

function gpuText(g: LiveGpu): string {
  const parts = [
    g.util_pct != null ? `${fmtInt(g.util_pct)} %` : null,
    g.mem_used_mb != null
      ? g.mem_total_mb != null
        ? `${fmtInt(g.mem_used_mb / 1024, 1)} / ${fmtInt(g.mem_total_mb / 1024, 1)} GiB`
        : `${fmtInt(g.mem_used_mb / 1024, 1)} GiB`
      : null,
    g.temp_c != null ? `${fmtInt(g.temp_c)} °C` : null,
    g.power_w != null ? `${fmtInt(g.power_w)} W` : null,
  ].filter(Boolean);
  return parts.length ? parts.join(", ") : NO_VALUE;
}

function ActiveRun({ item, now }: { item: LiveRun; now: number }) {
  const t = useT();
  const run = item.run;
  const name = runHeading(run.model, run.dataset);
  const { details } = splitTitle(run.title);
  const training = isTraining(item);
  const frac = runFraction(item);
  const pct = frac == null ? null : Math.round(frac * 1000) / 10;
  const elapsed = secondsSince(item.started_at, training ? now : (item.last_event_at ?? now));
  const quiet = secondsSince(item.last_event_at, now);
  const where = liveText(item.progress) || (run.planned_epochs ? t("runs.live.epochs", { done: run.epochs_done, total: run.planned_epochs }) : "");
  return (
    <li className="flex flex-col gap-3 border-b border-rule py-4 first:pt-0 last:border-b-0">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-0.5">
          <Link to={`/runs/${run.id}/console`} className="font-semibold text-ink [overflow-wrap:anywhere] hover:underline" title={run.model || undefined}>
            {name}
          </Link>
          {details && <span className="text-ui text-ink-2">{details}</span>}
          <span className="text-ui text-ink-2">{run.env}</span>
          {item.job_id && (
            <Link to={`/launch/jobs/${item.job_id}`} className="text-ui">
              {t("live.job")}
            </Link>
          )}
        </div>
        <StatePill tone={training ? "ok" : "warn"}>{run.state_label}</StatePill>
      </div>
      {frac != null && (
        <div className="flex flex-col gap-1">
          <div className="flex justify-between gap-4 text-xs text-ink-2">
            <span>{where}</span>
            <span className="tabular-nums">{pct == null ? NO_VALUE : `${fmtInt(pct, 1)} %`}</span>
          </div>
          <div role="progressbar" aria-label={t("runs.live.progress", { name })} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct ?? undefined} className="h-1.5 w-full overflow-hidden rounded-full bg-rule">
            <div className="h-full bg-ink transition-[width] duration-500 motion-reduce:transition-none" style={{ width: `${pct ?? 0}%` }} />
          </div>
        </div>
      )}
      <dl className="m-0 grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3 xl:grid-cols-6">
        <Fact label={t("live.elapsed")} value={fmtDuration(elapsed)} />
        <Fact label={t("live.eta")} value={item.eta ? fmtDate(item.eta) : NO_VALUE} />
        <Fact
          label={t("live.best", { metric: run.metric_name })}
          value={fmtMetric(run.best_val)}
          sub={item.best_epoch != null ? t("console.atEpoch", { n: item.best_epoch }) : undefined}
        />
        <Fact
          label={t("live.rate")}
          value={item.samples_per_s != null ? fmtInt(item.samples_per_s) : NO_VALUE}
          sub={PER_PROCESS.has(run.mode) ? t("live.perProcess") : undefined}
        />
        <Fact label={t("live.lastEvent")} value={quiet == null ? NO_VALUE : t("live.ago", { time: fmtDuration(quiet) })} />
        <Fact
          label={t("live.alerts")}
          value={item.criticals || item.warnings ? t("live.alertCount", { c: item.criticals, w: item.warnings }) : t("live.noAlerts")}
        />
      </dl>
      {item.gpus.length > 0 && (
        <ul className="m-0 flex list-none flex-col gap-0.5 p-0 text-ui">
          {item.gpus.map((g, i) => (
            <li key={i} className="tabular-nums">
              <span className="text-ink-2">{t("live.gpu", { i, name: g.name })}</span> <span>{gpuText(g)}</span>
            </li>
          ))}
        </ul>
      )}
      {item.last_alert && (
        <p className="m-0 flex items-start gap-2 text-ui">
          <LevelIcon level={item.last_alert.level === "critical" ? "error" : "warn"} className="mt-0.5" />
          <span>
            {item.last_alert.message}
            {item.last_alert.epoch != null && <span className="text-ink-2"> {t("live.inEpoch", { n: item.last_alert.epoch })}</span>}
          </span>
        </p>
      )}
    </li>
  );
}

function Jobs({ jobs, now }: { jobs: JobRow[]; now: number }) {
  const t = useT();
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-ui">
        <thead>
          <tr>
            <th className={TH}>{t("live.col.job")}</th>
            <th className={TH}>{t("live.col.model")}</th>
            <th className={TH}>{t("live.col.state")}</th>
            <th className={TH}>{t("live.col.launched")}</th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((j) => (
            <tr key={j.id} className="group">
              <td className={TD}>
                <Link to={`/launch/jobs/${j.id}`}>{j.id}</Link>
              </td>
              <td className={TD}>{j.model ?? j.config}</td>
              <td className={TD}>
                <StatePill tone={j.status === "running" ? "info" : j.status === "failed" ? "error" : "neutral"}>
                  {j.status === "running" ? t("live.starting") : j.status === "failed" ? t("live.jobFailed", { code: j.exit_code ?? "?" }) : t("live.jobEnded")}
                </StatePill>
              </td>
              <td className={`${TD} tabular-nums`}>{t("live.ago", { time: fmtDuration(secondsSince(j.started, now)) })}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Ended({ items }: { items: LiveRun[] }) {
  const t = useT();
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-ui">
        <thead>
          <tr>
            <th className={TH}>{t("live.col.run")}</th>
            <th className={TH}>{t("live.col.state")}</th>
            <th className={TH}>{t("live.col.best")}</th>
            <th className={TH}>{t("live.col.duration")}</th>
            <th className={TH}>{t("live.col.ended")}</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => {
            const r = item.run;
            return (
              <tr key={r.id} className="group">
                <td className={TD}>
                  <Link to={`/runs/${r.id}`} className="font-medium" title={r.model || undefined}>
                    {runHeading(r.model, r.dataset)}
                  </Link>
                  <span className="ml-2 text-ink-2">{splitTitle(r.title).details}</span>
                </td>
                <td className={TD}>
                  <StatePill tone={toneOf(r.tone)}>{r.state_label}</StatePill>
                </td>
                <td className={`${TD} tabular-nums`}>{r.best_val != null ? `${r.metric_name} ${fmtMetric(r.best_val)}` : NO_VALUE}</td>
                <td className={`${TD} tabular-nums`}>{fmtDuration(r.duration_s)}</td>
                <td className={`${TD} tabular-nums`}>{item.ended_at != null ? fmtDateTime(new Date(item.ended_at * 1000)) : NO_VALUE}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Slurm's own state name, translated when it is a known one. */
function slurmState(state: string, t: TFunction): string {
  return SLURM_STATES.has(state) ? t(`live.slurm.${state}` as MessageKey) : state;
}
const SLURM_STATES = new Set(["PENDING", "RUNNING", "COMPLETING", "SUSPENDED", "FAILED", "CANCELLED", "TIMEOUT"]);
const SYNC_ERRORS = new Set(["no_connection", "timeout", "remote_failed", "rsync_failed", "no_rsync"]);

function fmtSize(bytes: number): string {
  if (bytes < 1024) return `${fmtInt(bytes)} B`;
  return bytes < 1024 * 1024 ? `${fmtInt(bytes / 1024, 1)} KiB` : `${fmtInt(bytes / 1024 / 1024, 1)} MiB`;
}

/** One remote cluster: how fresh its copy of the logs is and what its scheduler holds. */
function Remote({ remote: r, now }: { remote: RemoteSync; now: number }) {
  const t = useT();
  const health = remoteHealth(r, now);
  const since = secondsSince(r.last_ok, now);
  const reason = r.error_code && SYNC_ERRORS.has(r.error_code) ? t(`live.remote.error.${r.error_code}` as MessageKey) : (r.error ?? "");
  const offset = r.clock_offset_s != null && Math.abs(r.clock_offset_s) >= 5 ? r.clock_offset_s : null;
  return (
    <li className="flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <span className="font-semibold">{r.name}</span>
          <span className="text-ui text-ink-2 tabular-nums">
            {since == null ? t("live.remote.never") : t("live.remote.synced", { time: fmtDuration(since) })}
          </span>
        </div>
        <StatePill tone={health === "ok" ? "ok" : health === "failed" || health === "never" ? "error" : "warn"}>{t(`live.remote.health.${health}`)}</StatePill>
      </div>
      {r.ok && <p className="m-0 text-xs text-ink-2">{t("live.remote.files", { n: r.files_copied, size: fmtSize(r.bytes) })}</p>}
      {!r.ok && (
        <p className="m-0 flex items-start gap-2 text-ui">
          <LevelIcon level="error" className="mt-0.5" />
          <span>{t("live.remote.failed", { reason })}</span>
        </p>
      )}
      {health !== "ok" && (
        <p className="m-0 text-ui">
          {t("live.remote.stale", { min: REMOTE_STALE_S / 60 })} <code className="font-mono">paravit sync --machine {r.name} --host &lt;user@host&gt; --every 30</code>
        </p>
      )}
      {offset != null && <p className="m-0 text-xs text-ink-2">{t("live.remote.offset", { s: fmtInt(offset) })}</p>}
      <Queue remote={r} now={now} />
    </li>
  );
}

function Queue({ remote: r, now }: { remote: RemoteSync; now: number }) {
  const t = useT();
  if (r.queue == null) return <p className="m-0 text-ui text-ink-2">{t("live.remote.noQueue")}</p>;
  const age = secondsSince(r.queue_at, now);
  return (
    <div className="flex flex-col gap-1.5">
      <p className="m-0 text-xs text-ink-2">
        {t("live.remote.queue")}
        {age != null && `, ${t("live.remote.queueAt", { time: fmtDuration(age) })}`}
      </p>
      {r.queue.length === 0 ? (
        <p className="m-0 text-ui text-ink-2">{t("live.remote.queueEmpty")}</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-ui">
            <thead>
              <tr>
                <th className={TH}>{t("live.col.jobId")}</th>
                <th className={TH}>{t("live.col.name")}</th>
                <th className={TH}>{t("live.col.state")}</th>
                <th className={TH}>{t("live.col.elapsed")}</th>
                <th className={TH}>{t("live.col.where")}</th>
              </tr>
            </thead>
            <tbody>
              {r.queue.map((q) => (
                <tr key={q.id} className="group">
                  <td className={`${TD} tabular-nums`}>{q.id}</td>
                  <td className={TD}>{q.name}</td>
                  <td className={TD}>{slurmState(q.state, t)}</td>
                  <td className={`${TD} tabular-nums`}>{q.elapsed}</td>
                  <td className={TD}>{q.where}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
