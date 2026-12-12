import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { DatasetView } from "../../lib/api";
import { compareDatasetHref, runsOfDatasetHref } from "../../lib/datasets";
import { datasetName, modelName } from "../../lib/names";
import { splitTitle } from "../../lib/runs";
import { cn, fmtDate, fmtMetric } from "../../lib/utils";
import { Block } from "../predictor/common";
import { EmptyState, Panel, StatusDot, TD, TH, toneOf } from "../ui/primitives";

/** The best runs of the dataset by its main metric: the same figures as the table of Runs (the first
 * one is the card of ``/api/runs/best``), with the way on to Compare and to the filtered table. */
export function BestRuns({ view }: { view: DatasetView }) {
  const t = useT();
  const r = view.runs;
  const dataset = datasetName(view.name);
  return (
    <Block id="runs" title={t("ds.runs.title")} note={r.metric_name ? t(r.primary ? "ds.runs.leadMain" : "ds.runs.lead", { metric: r.metric_name, scored: r.n_scored, n: r.n_runs }) : undefined}>
      {r.n_runs === 0 ? (
        <EmptyState>
          {t("ds.runs.none")} <Link to="/launch">{t("ds.runs.launch")}</Link>
        </EmptyState>
      ) : r.best.length === 0 ? (
        <EmptyState>{t("ds.runs.noScored", { n: r.n_runs })}</EmptyState>
      ) : (
        <Panel className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("ds.runs.col", { dataset })}</caption>
            <thead>
              <tr>
                <th scope="col" className={cn(TH, "w-14 pl-6")}>{t("ds.runs.rank")}</th>
                <th scope="col" className={TH}>{t("runs.col.run")}</th>
                <th scope="col" className={cn(TH, "text-right")}>{t("runs.col.best")} ({r.metric_name})</th>
                <th scope="col" className={cn(TH, "text-right max-sm:hidden")}>{t("runs.col.test")}</th>
                <th scope="col" className={cn(TH, "pr-6 max-md:hidden")}>{t("runs.col.started")}</th>
              </tr>
            </thead>
            <tbody>
              {r.best.map((run, i) => (
                <tr key={run.run_id} className="group hover:bg-surface-2">
                  <td className={cn(TD, "pl-6 tabular-nums text-ink-2")}>{i + 1}</td>
                  <td className={cn(TD, "min-w-0")}>
                    <Link to={`/runs/${run.run_id}`} className="font-medium text-ink hover:text-accent hover:underline" title={run.model || run.title}>
                      {run.model ? modelName(run.model) : t("names.unknownModel")}
                    </Link>
                    <span className="ml-2 text-ink-2">{splitTitle(run.title).details}</span>
                    <span className="ml-2 inline-flex items-center gap-1.5 whitespace-nowrap text-ink-2">
                      <StatusDot tone={toneOf(run.state === "completed" ? "ok" : "info")} />
                      {run.state_label}
                    </span>
                  </td>
                  <td className={cn(TD, "text-right font-semibold tabular-nums", i === 0 && "text-accent")}>{fmtMetric(run.best_val)}</td>
                  <td className={cn(TD, "text-right tabular-nums max-sm:hidden")}>{fmtMetric(run.test)}</td>
                  <td className={cn(TD, "pr-6 whitespace-nowrap text-ink-2 max-md:hidden")}>{fmtDate(run.started_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}
      {r.missing_metric && r.metric_name && (
        <p className="m-0 text-ui text-ink-2">{t("ds.runs.fallback", { missing: r.missing_metric, metric: r.metric_name })}</p>
      )}
      {r.n_without_metric > 0 && r.metric_name && r.primary && (
        <p className="m-0 text-ui text-ink-2">{t("ds.runs.skipped", { k: r.n_without_metric, metric: r.metric_name })}</p>
      )}
      {r.n_runs > 0 && (
        <p className="m-0 flex flex-wrap gap-x-6 gap-y-1 text-ui">
          <Link to={compareDatasetHref(view.name)}>{t("ds.runs.compare", { dataset })}</Link>
          <Link to={runsOfDatasetHref(view.name)}>{t("ds.runs.all", { n: r.n_runs })}</Link>
        </p>
      )}
    </Block>
  );
}
