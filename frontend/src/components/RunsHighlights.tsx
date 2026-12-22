import { useQuery } from "@tanstack/react-query";
import { ChevronDown } from "lucide-react";
import { Link } from "react-router-dom";
import { useT } from "../i18n";
import { api, type RunRow } from "../lib/api";
import { compareSearch, EMPTY_STATE } from "../lib/compare";
import { LIVE_MS } from "../lib/live";
import { useStoredFlag } from "../lib/storedFlag";
import { datasetName, modelName, runHeading } from "../lib/names";
import { runProgress, runningRuns, splitTitle } from "../lib/runs";
import { cn, fmtDate, fmtDuration, fmtMetric } from "../lib/utils";
import { Panel } from "./ui/primitives";

/** The two blocks above the Runs table: what is training now and the best run of each dataset.
 * A block with nothing to say is not drawn, so the table does not move down for an empty box. */
export function RunsHighlights({ runs }: { runs: RunRow[] }) {
  const running = runningRuns(runs);
  return (
    <div className="flex flex-col gap-3">
      {running.length > 0 && <RunningNow runs={running} />}
      <BestByDataset live={running.length > 0} />
    </div>
  );
}

function RunningNow({ runs }: { runs: RunRow[] }) {
  const t = useT();
  return (
    <Panel className="flex flex-col gap-3 p-4" aria-labelledby="runs-live-title" role="region">
      <div className="flex items-center gap-2.5">
        <span aria-hidden className="size-2 rounded-full bg-serious motion-safe:animate-pulse" />
        <h2 id="runs-live-title" className="m-0 text-base font-semibold">
          {t("runs.live.title")}
        </h2>
        <Link to="/live" className="ml-auto text-ui">
          {t("runs.live.all")}
        </Link>
      </div>
      <ul className="m-0 flex list-none flex-col gap-4 p-0">
        {runs.map((r) => (
          <RunningRow key={r.id} run={r} />
        ))}
      </ul>
    </Panel>
  );
}

function RunningRow({ run }: { run: RunRow }) {
  const t = useT();
  const { details } = splitTitle(run.title);
  const name = runHeading(run.model, run.dataset);
  const p = runProgress(run);
  const parts = [
    p.total != null
      ? t("runs.live.epochs", { done: p.done, total: p.total })
      : p.done > 0
        ? t("runs.live.epochsSoFar", { done: p.done })
        : t("runs.live.starting"),
    p.elapsed != null ? t("runs.live.elapsed", { time: fmtDuration(p.elapsed) }) : null,
    p.estimate != null ? t("runs.live.estimate", { time: fmtDuration(p.estimate) }) : null,
  ].filter(Boolean);
  return (
    <li className="flex flex-col gap-1.5">
      <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-0.5">
        <Link to={`/runs/${run.id}`} className="font-medium text-ink [overflow-wrap:anywhere] hover:text-ink hover:underline" title={run.model || undefined}>
          {name}
        </Link>
        {details && <span className="text-ui text-ink-2">{details}</span>}
        <span className="text-ui text-ink-2">{run.env}</span>
      </div>
      {p.fraction != null && (
        <div
          role="progressbar"
          aria-label={t("runs.live.progress", { name })}
          aria-valuemin={0}
          aria-valuemax={p.total ?? undefined}
          aria-valuenow={p.done}
          className="h-1 w-full max-w-xl bg-rule"
        >
          <div className="h-full bg-ink" style={{ width: `${Math.round(p.fraction * 100)}%` }} />
        </div>
      )}
      <p className="tnum m-0 text-ui text-ink-2">{parts.join(", ")}</p>
    </li>
  );
}

const BEST_TH = "border-b border-rule py-1.5 pr-6 text-left font-medium whitespace-nowrap";
const BEST_TD = "border-b border-rule-soft py-1.5 pr-6 align-baseline in-[tr:last-child]:border-b-0";

function BestByDataset({ live }: { live: boolean }) {
  const t = useT();
  // Folded or not is the reader's choice, kept between visits.
  const [open, setOpen] = useStoredFlag("runs.best.open", true);
  // A run that finishes while this page is open can become the best: ask again at the pace of the runs.
  const { data } = useQuery({ queryKey: ["runs-best"], queryFn: api.bestRuns, refetchInterval: live ? LIVE_MS : false, retry: false });
  if (!data?.length) return null;
  return (
    <section aria-labelledby="runs-best-title" className="panel">
      <div className={cn("flex min-h-11 flex-wrap items-center gap-x-4 px-4 py-1.5", open && "border-b border-rule-soft")}>
        <h2 id="runs-best-title" className="m-0 text-base font-semibold">
          <button
            type="button"
            aria-expanded={open}
            aria-controls="runs-best-list"
            onClick={() => setOpen(!open)}
            className="inline-flex cursor-pointer items-center gap-1 text-left"
          >
            <ChevronDown aria-hidden size={16} strokeWidth={1.8} className={cn("transition-transform motion-reduce:transition-none", !open && "-rotate-90")} />
            {t("runs.best.title")}
          </button>
        </h2>
        {open && <p className="m-0 text-ui text-ink-2">{t("runs.best.lead")}</p>}
      </div>
      <div id="runs-best-list" hidden={!open} className="overflow-x-auto px-4 pb-1.5">
        <table className="w-full border-collapse text-ui">
          <thead>
            <tr className="narrow text-xs text-ink-2">
              <th scope="col" className={BEST_TH}>{t("runs.best.col.dataset")}</th>
              <th scope="col" className={cn(BEST_TH, "text-right")}>{t("runs.best.col.val")}</th>
              <th scope="col" className={cn(BEST_TH, "text-right")}>{t("runs.best.col.test")}</th>
              <th scope="col" className={BEST_TH}>{t("runs.best.col.metric")}</th>
              <th scope="col" className={BEST_TH}>{t("runs.best.col.model")}</th>
              <th scope="col" className={BEST_TH}>{t("runs.best.col.from")}</th>
              <th scope="col" className={BEST_TH}><span className="sr-only">{t("nav.compare")}</span></th>
            </tr>
          </thead>
          <tbody>
            {data.map((b) => (
              <tr key={b.dataset}>
                <th scope="row" className={cn(BEST_TD, "text-left font-semibold whitespace-nowrap")} title={b.dataset}>
                  {datasetName(b.dataset)}
                </th>
                <td className={cn(BEST_TD, "tnum text-right font-semibold")}>{fmtMetric(b.best_val)}</td>
                <td className={cn(BEST_TD, "tnum text-right")}>{b.test != null ? fmtMetric(b.test) : ""}</td>
                <td className={cn(BEST_TD, "text-ink-2")}>
                  {b.metric_name}
                  {b.missing_metric && <span className="text-xs">{` (${t("runs.best.fallback", { missing: b.missing_metric, metric: b.metric_name })})`}</span>}
                </td>
                <td className={BEST_TD} title={`${b.model || b.title}, ${fmtDate(b.started_at)}`}>
                  <Link to={`/runs/${b.run_id}`} className="text-ink hover:text-ink hover:underline">
                    {b.model ? modelName(b.model) : splitTitle(b.title).name}
                  </Link>
                </td>
                <td className={cn(BEST_TD, "text-ink-2")}>
                  {b.n_without_metric ? t("runs.best.ofSkipped", { n: b.n_runs, k: b.n_without_metric, metric: b.metric_name }) : b.n_runs === 1 ? t("runs.best.one") : t("runs.best.of", { n: b.n_runs })}
                </td>
                <td className={cn(BEST_TD, "pr-0 text-right whitespace-nowrap")}>
                  <Link to={`/compare${compareSearch({ ...EMPTY_STATE, dataset: b.dataset })}`} aria-label={t("runs.best.compare", { dataset: datasetName(b.dataset) })} className="text-ink-2 hover:text-ink">
                    {t("nav.compare")}
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
