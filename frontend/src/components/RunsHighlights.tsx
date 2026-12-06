import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../i18n";
import { api, type RunRow } from "../lib/api";
import { compareSearch, EMPTY_STATE } from "../lib/compare";
import { LIVE_MS } from "../lib/live";
import { datasetName, modelName, runHeading } from "../lib/names";
import { runProgress, runningRuns, splitTitle } from "../lib/runs";
import { fmtDate, fmtDuration, fmtMetric } from "../lib/utils";
import { Panel } from "./ui/primitives";

/** The two blocks above the Runs table: what is training now and the best run of each dataset.
 * A block with nothing to say is not drawn, so the table does not move down for an empty box. */
export function RunsHighlights({ runs }: { runs: RunRow[] }) {
  const running = runningRuns(runs);
  return (
    <div className="flex flex-col gap-5">
      {running.length > 0 && <RunningNow runs={running} />}
      <BestByDataset live={running.length > 0} />
    </div>
  );
}

function RunningNow({ runs }: { runs: RunRow[] }) {
  const t = useT();
  return (
    <Panel className="flex flex-col gap-4 p-5 md:p-6" aria-labelledby="runs-live-title" role="region">
      <div className="flex items-center gap-2.5">
        <span aria-hidden className="size-2 rounded-full bg-accent motion-safe:animate-pulse" />
        <h2 id="runs-live-title" className="text-[19px] leading-6 font-semibold tracking-[-0.01em]">
          {t("runs.live.title")}
        </h2>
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
        <Link to={`/runs/${run.id}`} className="font-medium text-ink [overflow-wrap:anywhere] hover:text-accent hover:underline" title={run.model || undefined}>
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
          className="h-1.5 w-full max-w-xl overflow-hidden rounded-full bg-surface-2"
        >
          <div className="h-full rounded-full bg-accent" style={{ width: `${Math.round(p.fraction * 100)}%` }} />
        </div>
      )}
      <p className="tnum m-0 text-ui text-ink-2">{parts.join(", ")}</p>
    </li>
  );
}

function BestByDataset({ live }: { live: boolean }) {
  const t = useT();
  // A run that finishes while this page is open can become the best: ask again at the pace of the runs.
  const { data } = useQuery({ queryKey: ["runs-best"], queryFn: api.bestRuns, refetchInterval: live ? LIVE_MS : false, retry: false });
  if (!data?.length) return null;
  return (
    <section aria-labelledby="runs-best-title" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline gap-x-4">
        <h2 id="runs-best-title" className="text-[19px] leading-6 font-semibold tracking-[-0.01em]">
          {t("runs.best.title")}
        </h2>
        <p className="m-0 text-ui text-ink-2">{t("runs.best.lead")}</p>
      </div>
      <ul className="m-0 grid list-none grid-cols-1 gap-3 p-0 sm:grid-cols-2 lg:grid-cols-3">
        {data.map((b) => (
          <li key={b.dataset}>
            <Panel className="flex h-full flex-col gap-3 p-5">
              <p className="m-0 text-ui font-medium text-ink-2" title={b.dataset}>
                {datasetName(b.dataset)}
              </p>
              <div>
                <p className="tnum m-0 text-[32px] leading-none font-semibold tracking-[-0.025em]">{fmtMetric(b.best_val)}</p>
                <p className="m-0 mt-1.5 text-ui text-ink-2">
                  {t("runs.best.val", { metric: b.metric_name })}
                  {b.test != null && <span className="tnum">{`, ${t("runs.best.test", { value: fmtMetric(b.test) })}`}</span>}
                </p>
              </div>
              {b.missing_metric && <p className="m-0 text-ui text-ink-2">{t("runs.best.fallback", { missing: b.missing_metric, metric: b.metric_name })}</p>}
              <p className="m-0 text-ui">
                <Link to={`/runs/${b.run_id}`} className="font-medium text-ink hover:text-accent hover:underline" title={b.model || b.title}>
                  {b.model ? modelName(b.model) : splitTitle(b.title).name}
                </Link>
                <span className="text-ink-2">{`, ${fmtDate(b.started_at)}`}</span>
              </p>
              <div className="mt-auto flex flex-wrap items-baseline justify-between gap-x-3 text-ui text-ink-2">
                <span>{b.n_without_metric ? t("runs.best.ofSkipped", { n: b.n_runs, k: b.n_without_metric, metric: b.metric_name }) : t("runs.best.of", { n: b.n_runs })}</span>
                <Link to={`/compare${compareSearch({ ...EMPTY_STATE, dataset: b.dataset })}`}>{t("runs.best.compare", { dataset: datasetName(b.dataset) })}</Link>
              </div>
            </Panel>
          </li>
        ))}
      </ul>
    </section>
  );
}
