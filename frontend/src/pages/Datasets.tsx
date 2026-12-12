import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { PageTitle, Panel, StatePill } from "../components/ui/primitives";
import { useT } from "../i18n";
import { api, type DatasetRow } from "../lib/api";
import { classCount, datasetHref, sizeLine, taskKey } from "../lib/datasets";
import { datasetName, modelName } from "../lib/names";
import { fmtMetric } from "../lib/utils";

/** The index: one panel per dataset the registry knows, with or without runs or data here. */
export function DatasetsPage() {
  const t = useT();
  const q = useQuery({ queryKey: ["datasets"], queryFn: api.datasets });
  return (
    <Page className="flex flex-col gap-8">
      <header className="flex flex-col gap-1.5">
        <PageTitle>{t("ds.index.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">{t("ds.index.lead")}</p>
      </header>
      {q.isPending && <p className="text-ink-2">{t("ds.index.loading")}</p>}
      {q.error && <Notice>{t("ds.index.loadError", { message: q.error.message })}</Notice>}
      {q.data && (
        <ul aria-label={t("ds.index.list")} className="m-0 grid list-none grid-cols-1 gap-4 p-0 md:grid-cols-2">
          {q.data.map((d) => (
            <li key={d.name}>
              <Card row={d} />
            </li>
          ))}
        </ul>
      )}
    </Page>
  );
}

function Card({ row }: { row: DatasetRow }) {
  const t = useT();
  const sizes = sizeLine(row.sizes);
  return (
    <Panel className="flex h-full flex-col gap-4 p-5 sm:p-6">
      <div className="flex flex-col gap-1.5">
        <h2 className="m-0 text-[22px] leading-tight font-semibold tracking-[-0.02em]" title={row.name}>
          <Link to={datasetHref(row.name)} className="text-ink hover:text-accent hover:no-underline">
            {datasetName(row.name)}
          </Link>
        </h2>
        <p className="m-0 text-ui text-ink-2">{row.headline}</p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <StatePill tone="neutral">{t(taskKey(row.task, row.ordinal))}</StatePill>
        {row.external && <StatePill tone="info">{t("ds.external")}</StatePill>}
        <StatePill tone={row.present ? "ok" : "warn"}>{row.present ? t("ds.here") : t("ds.notHere")}</StatePill>
      </div>
      <ul className="m-0 flex list-none flex-col gap-1 p-0 text-ui">
        <Line>{classCount(row.n_classes)}</Line>
        <Line>{sizes || t("ds.card.noSizes")}</Line>
        <Line>{t("ds.card.metric", { metric: row.metric_name })}</Line>
      </ul>
      <div className="mt-auto flex flex-col gap-0.5 border-t border-rule-soft pt-3 text-ui">
        {row.best ? (
          <>
            <p className="tnum m-0 font-medium">{t("ds.card.best", { value: fmtMetric(row.best.best_val), metric: row.best.metric_name })}</p>
            <p className="m-0 text-ink-2">
              <Link to={`/runs/${row.best.run_id}`} title={row.best.model || row.best.title}>
                {t("ds.card.bestOf", { model: row.best.model ? modelName(row.best.model) : t("names.unknownModel"), n: row.best.n_runs })}
              </Link>
            </p>
          </>
        ) : (
          <p className="m-0 text-ink-2">{row.n_runs > 0 ? t("ds.card.runs", { n: row.n_runs }) : t("ds.card.noRuns")}</p>
        )}
      </div>
    </Panel>
  );
}

function Line({ children }: { children: React.ReactNode }) {
  return <li className="text-ink-2">{children}</li>;
}
