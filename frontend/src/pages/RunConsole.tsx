import { useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import { useOutletContext } from "react-router-dom";
import { LiveGpus, LivePrediction, LiveSignals } from "../components/console/LiveCharts";
import { Page } from "../components/Layout";
import { Check, LevelIcon, PageTitle, Panel, Section, StatePill, type Tone } from "../components/ui/primitives";
import { useT } from "../i18n";
import type { MessageKey } from "../i18n/en";
import type { RunDetail } from "../lib/api";
import {
  etaSeconds,
  filterTimeline,
  runProgress,
  silenceSeconds,
  type ConsoleState,
  type TimelineFilter,
  type TimelineItem,
} from "../lib/console";
import { useRunStream, type StreamStatus } from "../lib/consoleStream";
import { fmtInt } from "../lib/format";
import { fmtClock } from "../lib/training";
import { cn, fmtDuration, fmtMetric } from "../lib/utils";

/** Seconds without any event (heartbeats come every 30 s) after which the console says so. */
const QUIET_S = 75;

const METRIC: Record<string, string> = { f1: "F1", f1_optimal: "F1*", auc: "AUC", qwk: "QWK" };

/** "Console": the run as it happens, from the live stream of its events and its log. A finished run
 * shows the same view of its whole history, with the end of the log. */
export function RunConsole() {
  const detail = useOutletContext<RunDetail>();
  return <Console key={detail.run.id} runId={detail.run.id} />;
}

function Console({ runId }: { runId: string }) {
  const t = useT();
  const { state, status, finalStatus } = useRunStream(runId);
  const over = status === "ended" || status === "error";
  const now = useNow(over ? null : 1000);
  // Charts and the comparison need the event stream: a run with only its log has neither.
  const hasStream = state.header != null || state.timeline.length > 0;
  return (
    <Page className="flex flex-col gap-8 md:gap-10">
      <header className="flex flex-col gap-1.5">
        <PageTitle>{t("console.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">{t("console.lead")}</p>
      </header>
      <Section title={t("console.progress")} description={<Connection status={status} finalStatus={finalStatus} state={state} now={now} />}>
        <Progress state={state} now={now} live={!over} />
      </Section>
      {hasStream && (
        <>
          <Section title={t("console.signals")} description={t("console.signalsDesc")}>
            <LiveSignals state={state} />
          </Section>
          <Section title={t("console.gpus")} description={t("console.gpusDesc")}>
            <LiveGpus state={state} live={!over} />
          </Section>
          <Section title={t("console.prediction")} description={t("console.predictionDesc")}>
            <LivePrediction runId={runId} state={state} />
          </Section>
        </>
      )}
      <Section title={t("console.timeline")} description={t("console.timelineDesc")}>
        <Timeline state={state} />
      </Section>
      <Section title={t("console.log")} description={t("console.logDesc")}>
        <LiveLog state={state} live={!over} />
      </Section>
    </Page>
  );
}

/** The clock in seconds, ticking every ``ms`` (null: stopped). */
function useNow(ms: number | null): number {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (ms == null) return;
    const id = window.setInterval(() => setNow(Date.now() / 1000), ms);
    return () => window.clearInterval(id);
  }, [ms]);
  return now;
}

const STATUS_TONE: Record<StreamStatus, Tone> = { connecting: "info", live: "ok", reconnecting: "warn", ended: "neutral", error: "error" };

function Connection({ status, finalStatus, state, now }: { status: StreamStatus; finalStatus: string | null; state: ConsoleState; now: number }) {
  const t = useT();
  const quiet = silenceSeconds(state, now);
  if (status === "ended") {
    // The end message names how the run ended; without one, only that the stream closed.
    const key = (finalStatus ? `console.final.${finalStatus}` : "console.status.ended") as MessageKey;
    return <StatePill tone="neutral">{t(key)}</StatePill>;
  }
  if (status === "error") {
    return (
      <span className="flex flex-col gap-1">
        <StatePill tone="error">{t("console.status.error")}</StatePill>
        <span className="text-ui text-ink-2">{t("console.errorHint")}</span>
      </span>
    );
  }
  return (
    <span className="flex flex-col gap-1">
      <StatePill tone={STATUS_TONE[status]}>{t(`console.status.${status}` as MessageKey)}</StatePill>
      {quiet != null && quiet > QUIET_S && <span className="text-ui text-ink-2">{t("console.quiet", { s: fmtDuration(quiet) })}</span>}
    </span>
  );
}

function Figure({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-ink-2">{label}</dt>
      <dd className="m-0 text-[22px] leading-tight font-semibold tracking-[-0.01em] tabular-nums">{value}</dd>
      {sub && <dd className="m-0 text-xs text-ink-2">{sub}</dd>}
    </div>
  );
}

/** A thin bar: done in ink, the rest a rule. */
function Bar({ label, frac }: { label: string; frac: number | null }) {
  const pct = frac == null ? 0 : Math.round(frac * 1000) / 10;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex justify-between text-xs text-ink-2">
        <span>{label}</span>
        <span className="tabular-nums">{frac == null ? "-" : `${fmtInt(pct, 1)} %`}</span>
      </div>
      <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={frac == null ? undefined : pct} className="h-1.5 w-full overflow-hidden rounded-full bg-rule">
        <div className="h-full bg-ink transition-[width] duration-500 motion-reduce:transition-none" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function Progress({ state, now, live }: { state: ConsoleState; now: number; live: boolean }) {
  const t = useT();
  const s = state;
  if (!s.header && s.timeline.length === 0) return <p className="m-0 text-ui text-ink-2">{t(live ? "console.waiting" : "console.noStream")}</p>;
  // Elapsed up to the end, or to now while the run is followed live (a stalled run: its last event).
  const until = s.end ? s.end.time : live ? Math.max(now, s.lastTime ?? now) : s.lastTime;
  const elapsed = s.startTime != null && until != null ? until - s.startTime : null;
  const eta = live ? etaSeconds(s, now) : null;
  const metric = METRIC[s.header?.selectMetric ?? ""] ?? s.header?.selectMetric ?? "";
  const epochFrac = s.batch != null && s.nBatches ? Math.min(1, s.batch / s.nBatches) : null;
  return (
    <div className="flex flex-col gap-5">
      <dl className="m-0 grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-3 xl:grid-cols-5">
        <Figure label={t("console.epoch")} value={s.epoch == null ? "-" : s.epochs ? `${s.epoch} / ${s.epochs}` : String(s.epoch)} />
        <Figure label={t("console.batch")} value={s.batch == null ? "-" : s.nBatches ? `${fmtInt(s.batch)} / ${fmtInt(s.nBatches)}` : fmtInt(s.batch)} />
        <Figure label={t("console.elapsed")} value={elapsed == null ? "-" : fmtClock(elapsed)} />
        <Figure label={t("console.eta")} value={fmtDuration(eta)} />
        <Figure
          label={metric ? t("console.bestOf", { metric }) : t("console.best")}
          value={s.best ? fmtMetric(s.best.value) : "-"}
          sub={s.best ? t("console.atEpoch", { n: s.best.epoch }) : undefined}
        />
      </dl>
      <div className="grid gap-4 sm:grid-cols-2">
        <Bar label={t("console.runBar")} frac={runProgress(s)} />
        {live && !s.end && <Bar label={s.epoch != null ? t("console.epochBar", { n: s.epoch }) : t("console.epoch")} frac={epochFrac} />}
      </div>
      {s.end?.error && <p className="m-0 text-ui text-critical">{s.end.error}</p>}
    </div>
  );
}

function Timeline({ state }: { state: ConsoleState }) {
  const t = useT();
  const [filter, setFilter] = useState<TimelineFilter>({ epochs: true, alerts: true, inspect: false });
  const items = useMemo(() => filterTimeline(state.timeline, filter).slice().reverse(), [state.timeline, filter]);
  const toggle = (k: keyof TimelineFilter) => (e: ChangeEvent<HTMLInputElement>) => setFilter((f) => ({ ...f, [k]: e.target.checked }));
  const start = state.startTime;
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-x-5 gap-y-2">
        <Check label={t("console.f.epochs")} checked={filter.epochs} onChange={toggle("epochs")} />
        <Check label={t("console.f.alerts")} checked={filter.alerts} onChange={toggle("alerts")} />
        <Check label={t("console.f.inspect")} checked={filter.inspect} onChange={toggle("inspect")} />
      </div>
      {items.length === 0 ? (
        <p className="m-0 text-ui text-ink-2">{t("console.noEvents")}</p>
      ) : (
        <ol className="m-0 flex max-h-[28rem] list-none flex-col overflow-auto p-0" aria-live="polite" aria-relevant="additions">
          {items.map((it) => (
            <li key={it.key} className="grid grid-cols-[4.5rem_1.25rem_minmax(0,1fr)] items-baseline gap-x-2 border-b border-rule-soft py-1.5 text-ui last:border-b-0">
              <span className="text-ink-2 tabular-nums">{start != null ? fmtClock(it.time - start) : ""}</span>
              <Marker item={it} />
              <ItemText item={it} metric={METRIC[state.header?.selectMetric ?? ""] ?? ""} />
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

function Marker({ item }: { item: TimelineItem }) {
  if (item.kind === "alert") return <LevelIcon level={item.level === "critical" ? "error" : "warn"} className="self-center" />;
  if (item.kind === "end") return <LevelIcon level={item.status === "failed" ? "error" : "info"} className="self-center" />;
  const cls = item.kind === "epoch" && item.best ? "bg-good" : item.kind === "inspect" ? "bg-rule-strong" : "bg-ink-3";
  return <span aria-hidden className={cn("size-2 self-center justify-self-center rounded-full", cls)} />;
}

/** Why the run stopped early (`reason` of the `early_stop` event); without it, the patience ran out. */
const STOP_TEXT: Record<string, MessageKey> = { time_budget: "console.ev.stopTime", energy_budget: "console.ev.stopEnergy" };

function ItemText({ item, metric }: { item: TimelineItem; metric: string }) {
  const t = useT();
  switch (item.kind) {
    case "start":
      return <span>{t("console.ev.start")}</span>;
    case "epoch":
      return (
        <span className="flex flex-wrap gap-x-4 tabular-nums">
          <span className="font-medium">{t("console.ev.epoch", { n: item.epoch ?? "-" })}</span>
          {item.value != null && metric && <span>{`${metric} ${fmtMetric(item.value)}`}</span>}
          {item.loss != null && <span className="text-ink-2">{t("console.ev.loss", { v: fmtMetric(item.loss) })}</span>}
          {item.seconds != null && <span className="text-ink-2">{fmtDuration(item.seconds)}</span>}
          {item.best && <span className="text-good">{t("console.ev.best")}</span>}
        </span>
      );
    case "alert":
      return (
        <span>
          {item.message || item.code}
          {item.epoch != null && <span className="text-ink-2"> {t("console.ev.inEpoch", { n: item.epoch })}</span>}
        </span>
      );
    case "stop":
      return <span>{t(STOP_TEXT[item.code ?? ""] ?? "console.ev.stop", { n: item.epoch ?? "-" })}</span>;
    case "end":
      return <span className="font-medium">{t(`console.final.${item.status ?? "completed"}` as MessageKey)}</span>;
    default:
      return (
        <span className="text-ink-2">
          {t("console.ev.inspect", { what: item.what ?? "" })}
          {item.epoch != null && ` ${t("console.ev.inEpoch", { n: item.epoch })}`}
        </span>
      );
  }
}

/** The log as it is written, on the dark plate. It follows the end unless the reader scrolls up or
 * pauses; pausing freezes the view while the lines keep arriving underneath. */
function LiveLog({ state, live }: { state: ConsoleState; live: boolean }) {
  const t = useT();
  const [paused, setPaused] = useState(false);
  const [onlyIssues, setOnlyIssues] = useState(false);
  const [frozen, setFrozen] = useState(state.log);
  const source = paused ? frozen : state.log;
  const lines = useMemo(() => (onlyIssues ? source.filter((l) => l.anomaly) : source), [source, onlyIssues]);
  const box = useRef<HTMLDivElement>(null);
  const atEnd = useRef(true);
  useEffect(() => {
    const el = box.current;
    if (el && atEnd.current) el.scrollTop = el.scrollHeight;
  }, [lines]);
  const pause = (on: boolean) => {
    if (on) setFrozen(state.log);
    setPaused(on);
  };
  const last = (l: ConsoleState["log"]) => (l.length ? l[l.length - 1]!.n : 0);
  const behind = paused ? last(state.log) - last(frozen) : 0;
  const width = String(lines.length ? lines[lines.length - 1]!.n : 1).length;
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        {live && <Check label={t("console.pause")} checked={paused} onChange={(e) => pause(e.target.checked)} />}
        <Check label={t("console.onlyIssues", { n: fmtInt(state.anomalies) })} checked={onlyIssues} onChange={(e) => setOnlyIssues(e.target.checked)} disabled={state.anomalies === 0 && !onlyIssues} />
        {behind > 0 && <span className="text-ui text-ink-2">{t("console.behind", { n: fmtInt(behind) })}</span>}
        <span className="ml-auto text-ui text-ink-2">{t("console.kept", { n: fmtInt(state.log.length) })}</span>
      </div>
      <Panel className="overflow-hidden rounded-slab border-0 bg-slab text-slab-ink">
        <div
          ref={box}
          tabIndex={0}
          role="region"
          aria-label={t("console.log")}
          onScroll={() => {
            const el = box.current;
            if (el) atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
          }}
          className="h-[max(18rem,calc(100vh-var(--sticky-top)-14rem))] overflow-auto px-4 py-3 sm:px-5"
        >
          {lines.length === 0 ? (
            <p className="m-0 text-ui text-slab-ink-2">{state.log.length ? t("console.noIssues") : t("console.noLog")}</p>
          ) : (
            <div role="log" aria-live="off" className="font-mono text-[13px] leading-5">
              {lines.map((l) => (
                <div key={l.n} className={cn("flex gap-4", l.anomaly && "-mx-2 bg-white/[0.08] px-2")}>
                  <span aria-hidden className="shrink-0 text-right text-slab-ink-2 select-none" style={{ minWidth: `${width}ch` }}>
                    {l.n}
                  </span>
                  <span className="min-w-0 break-all whitespace-pre-wrap">{l.text}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}
