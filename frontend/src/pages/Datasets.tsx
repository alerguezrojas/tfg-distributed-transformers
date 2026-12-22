import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { PageHead, StatePill } from "../components/ui/primitives";
import { useT } from "../i18n";
import { api, type DatasetRow } from "../lib/api";
import { classCount, datasetHref, sizeLine, taskKey } from "../lib/datasets";
import { datasetName, modelName } from "../lib/names";
import { fmtMetric } from "../lib/utils";

/** The index: one line per dataset the registry knows, with or without runs or data here. */
export function DatasetsPage() {
  const t = useT();
  const q = useQuery({ queryKey: ["datasets"], queryFn: api.datasets });
  return (
    <Page className="flex flex-col gap-4">
      <PageHead title={t("ds.index.title")} help={t("ds.index.lead")} />
      {q.isPending && <p className="text-ink-2">{t("ds.index.loading")}</p>}
      {q.error && <Notice>{t("ds.index.loadError", { message: q.error.message })}</Notice>}
      {q.data && (
        <ul aria-label={t("ds.index.list")} className="panel m-0 list-none p-0">
          {q.data.map((d) => (
            <li key={d.name} className="border-b border-rule-soft last:border-b-0">
              <DatasetLine row={d} />
            </li>
          ))}
        </ul>
      )}
    </Page>
  );
}

function DatasetLine({ row }: { row: DatasetRow }) {
  const t = useT();
  const sizes = sizeLine(row.sizes);
  return (
    <article className="grid gap-x-8 gap-y-2 px-4 py-3.5 md:grid-cols-[minmax(0,5fr)_minmax(0,3fr)_minmax(0,4fr)_minmax(0,3fr)]">
      <div className="min-w-0">
        <h2 className="m-0 text-base font-semibold" title={row.name}>
          <Link to={datasetHref(row.name)} className="text-ink hover:text-ink hover:underline">
            {datasetName(row.name)}
          </Link>
        </h2>
        <p className="m-0 text-ui text-ink-2">{row.headline}</p>
      </div>
      <div className="text-ui">
        <p className="m-0">{t(taskKey(row.task, row.ordinal))}</p>
        <p className="m-0 text-ink-2">{classCount(row.n_classes)}</p>
        {row.external && <p className="m-0 text-ink-2">{t("ds.external")}</p>}
      </div>
      <div className="text-ui">
        <p className="tnum m-0">{sizes || t("ds.card.noSizes")}</p>
        <p className="m-0">
          <StatePill tone={row.present ? "ok" : "warn"} className="text-ink-2">
            {row.present ? t("ds.here") : t("ds.notHere")}
          </StatePill>
        </p>
      </div>
      <div className="text-ui">
        {row.best ? (
          <>
            <p className="tnum m-0 font-medium">{t("ds.card.best", { value: fmtMetric(row.best.best_val), metric: row.best.metric_name })}</p>
            <p className="m-0">
              <Link to={`/runs/${row.best.run_id}`} title={row.best.model || row.best.title}>
                {t("ds.card.bestOf", { model: row.best.model ? modelName(row.best.model) : t("names.unknownModel"), n: row.best.n_runs })}
              </Link>
            </p>
          </>
        ) : (
          <>
            <p className="m-0 text-ink-2">{row.n_runs > 0 ? t("ds.card.runs", { n: row.n_runs }) : t("ds.card.noRuns")}</p>
            <p className="m-0 text-ink-2">{t("ds.card.metric", { metric: row.metric_name })}</p>
          </>
        )}
      </div>
    </article>
  );
}
