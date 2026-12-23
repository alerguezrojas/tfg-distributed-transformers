import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { useT, type TFunction } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { api, type LiveGpu, type LiveRun, type RemoteSync } from "../lib/api";
import { benchStep } from "../lib/benchmark";
import { IDLE_MS, isTraining, REMOTE_STALE_S, remoteHealth, runFraction, secondsSince } from "../lib/liveBoard";
import { LIVE_MS, liveText } from "../lib/live";
import { NOTIFY_FLAG, notifyPermission, useLiveBoard, type NotifyPermission } from "../lib/liveHooks";
import { modelName, runHeading } from "../lib/names";
import { splitTitle } from "../lib/runs";
import { useStoredFlag } from "../lib/storedFlag";
import { fmtInt } from "../lib/format";
import { fmtDate, fmtDuration, fmtMetric, NO_VALUE } from "../lib/utils";
import { Page } from "../components/Layout";
import { DatasetPicture } from "../components/dataset/DatasetPicture";
import { JobsList } from "../components/launch/JobsList";
import { QueueSection } from "../components/launch/QueueSection";
import { SweepsSection } from "../components/launch/SweepsSection";
import { Curve } from "../components/runs/Curve";
import { EmptyState, Level, PageHead, Section, StateText, TD, TH, Toggle } from "../components/ui/primitives";

/** What this machine is doing: the runs training or gone silent, the queue, the jobs launched from
 * the web and the remote clusters, with browser notifications on request. */
export function LivePage() {
  const t = useT();
  const { data, error, isPending } = useLiveBoard();
  return (
    <Page className="flex flex-col gap-4">
      <PageHead title={t("live.title")} help={t("live.lead", { s: LIVE_MS / 1000, idle: IDLE_MS / 1000 })}>
        <NotifyControl />
      </PageHead>
      {isPending ? (
        <p className="m-0 text-ink-2">{t("common.loading")}</p>
      ) : error || !data ? (
        <EmptyState>{t("live.error")}</EmptyState>
      ) : (
        <>
          <Section title={t("live.training")} description={t("live.trainingLead")}>
            <Measuring />
            {data.active.length ? (
              <ul className="m-0 flex list-none flex-col gap-4 p-0">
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
          <LocalQueue />
          <JobsList />
          {(data.remotes ?? []).length > 0 && (
            <Section title={t("live.remotes")} description={t("live.remotesLead")}>
              <ul className="m-0 flex list-none flex-col gap-6 p-0">
                {(data.remotes ?? []).map((r) => (
                  <Remote key={r.name} remote={r} now={data.now} />
                ))}
              </ul>
            </Section>
          )}
        </>
      )}
    </Page>
  );
}

/** The benchmark in course, if any: it holds the GPU, so nothing else can start. */
function Measuring() {
  const t = useT();
  const jobs = useQuery({ queryKey: ["benchmark-jobs"], queryFn: api.benchmarkJobs, staleTime: 0, refetchInterval: (q) => (q.state.data?.[0]?.status === "running" ? 4000 : 20_000) });
  const job = jobs.data?.[0];
  if (job?.status !== "running") return null;
  return (
    <p className="m-0 pb-3">
      <Link to="/launch?view=benchmark">{t("bench.measuring", { model: job.model ? modelName(job.model) : job.config })}</Link> <span className="text-ink-2">{benchStep(job)}</span>
    </p>
  );
}

/** The queue of this machine. The options of Launch say whether this page may change it. */
function LocalQueue() {
  const options = useQuery({ queryKey: ["launch-options"], queryFn: api.launchOptions, staleTime: 10_000 });
  const o = options.data;
  const readOnly = !o || o.read_only;
  const locked = !!o && !o.read_only && o.write_locked;
  return (
    <>
      <QueueSection readOnly={readOnly} locked={locked} known={!!o} />
      <SweepsSection readOnly={readOnly} locked={locked} />
    </>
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
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      {permission === "denied" && <p className="m-0 text-xs text-ink-2">{t("live.notify.denied")}</p>}
      <Toggle on={active} onClick={() => void toggle()} disabled={permission === "denied"} title={t("live.notify.help")}>
        {t(active ? "live.notify.on" : "live.notify.off")}
      </Toggle>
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
    <li className="panel flex min-w-0 overflow-hidden max-md:flex-col">
      <div aria-hidden className="flex shrink-0 bg-surface-2 max-md:h-24 md:w-44">
        <DatasetPicture dataset={run.dataset} />
      </div>
      <div className="flex min-w-0 flex-1 flex-col gap-4 p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
          <div className="min-w-0">
            <h3 className="m-0 text-lg leading-7 font-medium [overflow-wrap:anywhere]">
              <Link to={`/runs/${run.id}/console`} className="text-ink hover:text-ink hover:underline" title={run.model || undefined}>
                {name}
              </Link>
            </h3>
            <p className="m-0 flex flex-wrap gap-x-3 text-ui text-ink-2">
              {details && <span>{details}</span>}
              <span>{run.env}</span>
              {item.job_id && <Link to={`/launch/jobs/${item.job_id}`}>{t("live.job")}</Link>}
            </p>
          </div>
          {/* Training is what this section is about: only another state is said. */}
          {!training && <StateText tone="warn">{run.state_label}</StateText>}
        </div>
        <div className="grid items-end gap-x-8 gap-y-4 sm:grid-cols-[auto_minmax(0,1fr)]">
          <div>
            <p className="m-0 flex items-baseline gap-1.5">
              <span className="tnum text-[2rem] leading-10 font-medium tracking-tight">{fmtMetric(run.best_val)}</span>
              <span className="text-ui text-ink-2">{run.metric_name}</span>
            </p>
            <p className="m-0 text-xs text-ink-2">{item.best_epoch != null ? t("live.bestAt", { n: item.best_epoch }) : t("live.noBest")}</p>
          </div>
          <Curve values={run.curve ?? []} fill h={64} />
        </div>
        {frac != null && (
          <div className="flex flex-col gap-1.5">
            <div role="progressbar" aria-label={t("runs.live.progress", { name })} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct ?? undefined} className="h-1.5 w-full overflow-hidden rounded-full bg-rule">
              <div className="h-full bg-ink transition-[width] duration-500 motion-reduce:transition-none" style={{ width: `${pct ?? 0}%` }} />
            </div>
            <div className="flex justify-between gap-4 text-ui text-ink-2">
              <span>{where}</span>
              <span className="tabular-nums">{pct == null ? NO_VALUE : `${fmtInt(pct, 1)} %`}</span>
            </div>
          </div>
        )}
        <dl className="m-0 grid grid-cols-2 gap-x-6 gap-y-3 lg:grid-cols-5">
          <Fact label={t("live.elapsed")} value={fmtDuration(elapsed)} />
          <Fact label={t("live.eta")} value={item.eta ? fmtDate(item.eta) : NO_VALUE} />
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
          <p className="m-0 text-ui">
            <Level level={item.last_alert.level === "critical" ? "error" : "warn"} />
            <span>
              {item.last_alert.message}
              {item.last_alert.epoch != null && <span className="text-ink-2"> {t("live.inEpoch", { n: item.last_alert.epoch })}</span>}
            </span>
          </p>
        )}
      </div>
    </li>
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
        <StateText tone={health === "ok" ? "ok" : health === "failed" || health === "never" ? "error" : "warn"}>{t(`live.remote.health.${health}`)}</StateText>
      </div>
      {r.ok && <p className="m-0 text-xs text-ink-2">{t("live.remote.files", { n: r.files_copied, size: fmtSize(r.bytes) })}</p>}
      {!r.ok && (
        <p className="m-0 text-ui">
          <Level level="error" />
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
