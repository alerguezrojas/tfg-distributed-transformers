import { useQuery } from "@tanstack/react-query";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { BeforeTraining } from "../components/dataset/BeforeTraining";
import { BestRuns } from "../components/dataset/BestRuns";
import { Copies } from "../components/dataset/Copies";
import { Distribution } from "../components/dataset/Distribution";
import { Examples } from "../components/dataset/Examples";
import { Origin } from "../components/dataset/Origin";
import { FactSheet } from "../components/dataset/FactSheet";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { KpiStrip, type Kpi } from "../components/overview/KpiStrip";
import { PageTitle, StateText } from "../components/ui/primitives";
import { SectionNav } from "../components/ui/SectionNav";
import { useT, type TFunction } from "../i18n";
import { ApiError, api, type DatasetView } from "../lib/api";
import { sizeItems, splitLabel, taskKey } from "../lib/datasets";
import { fmtInt } from "../lib/format";
import { datasetName } from "../lib/names";

/** The sections of the page, for the "On this page" bar. */
const SECTIONS = [
  ["summary", "secnav.summary"],
  ["origin", "secnav.origin"],
  ["distribution", "secnav.distribution"],
  ["examples", "secnav.examples"],
  ["map", "secnav.map"],
  ["copies", "secnav.copies"],
  ["runs", "secnav.runs"],
  ["facts", "secnav.facts"],
] as const;

/** One dataset: what it is, how its classes are distributed (and where those figures come from),
 * an example of each class and its best runs. Read-only; the split shown lives in the address. */
export function DatasetPage() {
  const t = useT();
  const { name = "" } = useParams();
  const [search, setSearch] = useSearchParams();
  const q = useQuery({
    queryKey: ["dataset", name],
    queryFn: () => api.dataset(name),
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
  });
  const onSplit = (split: string) => {
    const next = new URLSearchParams(search);
    next.set("split", split);
    setSearch(next, { replace: true });
  };
  return (
    <>
      <SectionNav items={SECTIONS.map(([id, label]) => ({ id, label: t(label) }))} />
      <Page className="flex flex-col gap-4">
        <Link to="/datasets" className="inline-flex w-fit items-center gap-1.5 text-ui text-ink-2 hover:text-ink">
          {t("ds.page.back")}
        </Link>
        {q.isPending && <p className="text-ink-2">{t("ds.page.loading")}</p>}
        {q.error &&
          (q.error instanceof ApiError && q.error.status === 404 ? (
            <Notice>{t("ds.page.notFound", { name })}</Notice>
          ) : (
            <Notice>{t("ds.page.loadError", { name, message: q.error.message })}</Notice>
          ))}
        {q.data && <Body view={q.data} split={search.get("split")} onSplit={onSplit} />}
      </Page>
    </>
  );
}

function Body({ view, split, onSplit }: { view: DatasetView; split: string | null; onSplit: (s: string) => void }) {
  const t = useT();
  return (
    <>
      <header id="summary" className="flex flex-col gap-1.5">
        <PageTitle>{view.origin?.id ?? datasetName(view.name)}</PageTitle>
        <p className="m-0 max-w-3xl text-base text-ink-2">{view.headline}</p>
        {view.external && <p className="m-0 text-ui text-ink-2">{t("ds.external")}</p>}
        {!view.data.present && <StateText tone="warn">{t("ds.notHere")}</StateText>}
      </header>

      <KpiStrip label={t("ds.kpi.label")} items={sizeKpis(view, t)} />
      {view.ordinal && (
        <p className="m-0 -mt-6 max-w-3xl text-ui text-ink-2">{t("ds.classes.ordered", { names: view.classes.join(", ") })}</p>
      )}

      {view.origin && <Origin origin={view.origin} />}
      <Distribution view={view} split={split} onSplit={onSplit} />
      <Examples view={view} />
      <BeforeTraining dataset={view.name} />
      {view.copies && <Copies copies={view.copies} />}
      <BestRuns view={view} />
      <FactSheet view={view} />
    </>
  );
}

function sizeKpis(view: DatasetView, t: TFunction): Kpi[] {
  const note = view.size_source === "metadata" ? t("ds.kpi.measured") : view.size_source === "reference" ? t("ds.kpi.reference") : undefined;
  const items: Kpi[] = sizeItems(view.sizes).map(({ split, n }) => ({
    label: splitLabel(split),
    value: fmtInt(n),
    note,
  }));
  items.push({ label: t("ds.kpi.classes"), value: String(view.classes.length), note: t(taskKey(view.task, view.ordinal)) });
  return items;
}
