import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, ExternalLink } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { RankList } from "../components/model/RankList";
import { SeenFigure } from "../components/model/SeenFigure";
import { KpiStrip, type Kpi } from "../components/overview/KpiStrip";
import { Block } from "../components/predictor/common";
import { EmptyState, PageTitle, Plate, Segmented, TD, TH } from "../components/ui/primitives";
import { SectionNav } from "../components/ui/SectionNav";
import { useT, type TFunction } from "../i18n";
import { ApiError, api, type ModelView } from "../lib/api";
import { depthOf, fmtShort, predictModelHref, runsOfModelHref } from "../lib/models";
import { datasetName, modelName } from "../lib/names";
import { fmtGb } from "../lib/predictor";
import { cn, fmtMetric } from "../lib/utils";

const ModelBlock3D = lazy(() => import("../components/model/ModelBlock3D").then((m) => ({ default: m.ModelBlock3D })));

const SECTIONS = [
  ["summary", "secnav.summary"],
  ["view", "secnav.view"],
  ["block", "secnav.block"],
  ["stages", "secnav.stages"],
  ["cost", "secnav.cost"],
  ["results", "secnav.results"],
  ["facts", "secnav.facts"],
] as const;

/** One network: how it looks at an image, its stages, what it costs to train, how it has done here
 * and its sheet. Read-only. */
export function ModelPage() {
  const t = useT();
  const { name = "" } = useParams();
  const q = useQuery({
    queryKey: ["model", name],
    queryFn: () => api.model(name),
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
  });
  return (
    <>
      <SectionNav items={SECTIONS.filter(([id]) => id !== "block" || q.data?.block).map(([id, label]) => ({ id, label: t(label) }))} />
      <Page className="flex flex-col gap-8">
        <Link to="/models" className="inline-flex w-fit items-center gap-1.5 text-ui text-ink-2 hover:text-ink">
          <ArrowLeft aria-hidden size={14} strokeWidth={1.6} />
          {t("md.page.back")}
        </Link>
        {q.isPending && <p className="text-ink-2">{t("md.page.loading")}</p>}
        {q.error &&
          (q.error instanceof ApiError && q.error.status === 404 ? (
            <Notice>{t("md.page.notFound", { name })}</Notice>
          ) : (
            <Notice>{t("md.page.loadError", { name, message: q.error.message })}</Notice>
          ))}
        {q.data && <Body key={q.data.id} view={q.data} />}
      </Page>
    </>
  );
}

function Body({ view }: { view: ModelView }) {
  const t = useT();
  return (
    <>
      <header id="summary" className="flex flex-col gap-1.5">
        <PageTitle>{modelName(view.id)}</PageTitle>
        <p className="m-0 max-w-3xl text-base text-ink-2">{view.headline}</p>
      </header>
      <KpiStrip label={t("md.kpi.label")} items={kpis(view, t)} />
      <Block id="view" title={t("md.view.title")} note={view.idea}>
        <SeenFigure view={view} />
      </Block>
      {view.block && (
        <Block id="block" title={t("md.block.title")} note={t("md.block.lead")}>
          <Suspense fallback={<p className="text-ink-2">{t("status.loading", { what: t("net.what") })}</p>}>
            <ModelBlock3D shape={view.block} />
          </Suspense>
        </Block>
      )}
      <Stages view={view} />
      <Cost view={view} />
      <Results view={view} />
      <Facts view={view} />
    </>
  );
}

function kpis(v: ModelView, t: TFunction): Kpi[] {
  const depth = depthOf(v.stages);
  return [
    { label: t("md.kpi.params"), value: `${fmtShort(v.params_m)} M`, note: t("md.kpi.paramsNote") },
    { label: t("md.kpi.gflops"), value: `${fmtShort(v.gflops)} G`, note: t("md.kpi.gflopsNote", { px: v.img_size }) },
    { label: t("md.kpi.depth"), value: String(depth), note: v.stages.filter((s) => s.blocks > 0).length > 2 ? t("md.kpi.depthNote", { n: v.stages.filter((s) => s.key.startsWith("stage")).length }) : t("md.kpi.depthFlat") },
    { label: t("md.kpi.view"), value: v.full_view ? t("md.kpi.viewValue", { n: v.full_view }) : t("md.row.never"), note: t("md.kpi.viewNote") },
  ];
}

// -- Stages --------------------------------------------------------------------------------------

function Stages({ view }: { view: ModelView }) {
  const t = useT();
  return (
    <Block id="stages" title={t("md.stages.title")} note={t("md.stages.lead", { px: view.img_size })}>
      <div className="overflow-x-auto">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <caption className="sr-only">{t("md.stages.title")}</caption>
          <thead>
            <tr>
              <th scope="col" className={cn(TH, "pl-0")}>{t("md.stages.stage")}</th>
              <th scope="col" className={cn(TH, "text-right")}>{t("md.stages.blocks")}</th>
              <th scope="col" className={cn(TH, "text-right")}>{t("md.stages.grid")}</th>
              <th scope="col" className={cn(TH, "text-right")}>{t("md.stages.channels")}</th>
              <th scope="col" className={cn(TH, "min-w-36")}>{t("md.col.params")}</th>
              <th scope="col" className={cn(TH, "min-w-36 pr-0")}>{t("md.col.gflops")}</th>
            </tr>
          </thead>
          <tbody>
            {view.stages.map((s) => (
              <tr key={s.key} className="group">
                <th scope="row" className={cn(TD, "min-w-56 pl-0 text-left font-semibold")}>
                  {s.name}
                  {s.mixing && <span className="block font-normal text-ink-2">{s.mixing}</span>}
                </th>
                <td className={cn(TD, "text-right tabular-nums")}>{s.blocks || ""}</td>
                <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>{s.grid} × {s.grid}</td>
                <td className={cn(TD, "text-right tabular-nums")}>{s.channels}</td>
                <td className={TD}><Share value={s.params_m} total={view.params_m} unit="M" /></td>
                <td className={cn(TD, "pr-0")}><Share value={s.gflops} total={view.gflops} unit="G" /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Block>
  );
}

/** A figure of a stage and the part of the network's total it takes, as a bar. */
function Share({ value, total, unit }: { value: number; total: number; unit: string }) {
  const t = useT();
  const p = (value / total) * 100;
  return (
    <span className="block tabular-nums">
      <span className="flex justify-between gap-3">
        <span>{value < 0.005 ? "<0.01" : fmtShort(value)} {unit}</span>
        <span className="text-ink-2">{p < 1 ? "<1" : Math.round(p)}{t("ds.percent")}</span>
      </span>
      <span aria-hidden className="mt-1 block h-1 bg-rule-soft">
        <span className="block h-full bg-ink" style={{ width: `${Math.min(100, p)}%` }} />
      </span>
    </span>
  );
}

// -- Cost ----------------------------------------------------------------------------------------

function Cost({ view }: { view: ModelView }) {
  const t = useT();
  const [gpu, setGpu] = useState(view.speeds[0]?.key ?? "");
  const chosen = view.speeds.find((s) => s.key === gpu) ?? view.speeds[0];
  const measured = view.costs.some((c) => c.measured_img_s != null);
  return (
    <Block id="cost" title={t("md.cost.title")} note={t("md.cost.lead", { batch: view.batch, px: view.img_size })}>
      <div className="overflow-x-auto">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <caption className="sr-only">{t("md.cost.title")}</caption>
          <thead>
            <tr>
              <th scope="col" className={cn(TH, "pl-0")}>GPU</th>
              <th scope="col" className={cn(TH, "text-right")}>{t("md.cost.speed")}</th>
              {measured && <th scope="col" className={cn(TH, "text-right")}>{t("md.cost.measured")}</th>}
              <th scope="col" className={cn(TH, "text-right")}>{t("md.cost.memory")}</th>
              <th scope="col" className={cn(TH, "pr-0 text-right")}>{t("md.cost.batch")}</th>
            </tr>
          </thead>
          <tbody>
            {view.costs.map((c) => (
              <tr key={c.gpu} className="group">
                <th scope="row" className={cn(TD, "pl-0 text-left font-semibold whitespace-nowrap")}>
                  {c.gpu} <span className="font-normal text-ink-2">{c.vram_gb} GB</span>
                </th>
                <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>{Math.round(c.img_s)} img/s</td>
                {measured && (
                  <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>
                    {c.measured_img_s != null ? `${Math.round(c.measured_img_s)} img/s` : <span className="text-ink-2">{t("md.cost.notMeasured")}</span>}
                  </td>
                )}
                <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>
                  {fmtGb(c.memory_gb)}
                  {!c.fits && <span className="text-ink-2"> ({t("md.cost.noFit")})</span>}
                </td>
                <td className={cn(TD, "pr-0 text-right tabular-nums")}>{c.max_batch || t("md.cost.none")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {view.n_runs > 0 && (
        <p className="m-0 text-ui">
          <Link to={predictModelHref(view.id, view.img_size, view.batch)}>{t("md.cost.predict")}</Link>
        </p>
      )}
      {chosen && (
        <Plate className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
            <h3 className="m-0 text-base font-semibold">{t("md.speed.title")}</h3>
            {view.speeds.length > 1 && (
              <Segmented label="GPU" options={view.speeds.map((s) => ({ value: s.key, label: s.key }))} value={chosen.key} onChange={setGpu} />
            )}
          </div>
          <p className="m-0 max-w-prose text-ui text-ink-2">{t("md.speed.lead")}</p>
          <RankList points={chosen.points} own={view.id} format={(v) => (v >= 100 ? v.toFixed(0) : v.toFixed(1))} label={t("md.speed.title")} />
        </Plate>
      )}
    </Block>
  );
}

// -- Results -------------------------------------------------------------------------------------

function Results({ view }: { view: ModelView }) {
  const t = useT();
  return (
    <Block id="results" title={t("md.results.title")} note={view.results.length ? t("md.results.lead") : undefined}>
      {view.results.length === 0 ? (
        <EmptyState>
          {view.n_runs ? t("md.results.noScored", { n: view.n_runs }) : t("md.results.none")} <Link to="/launch">{t("ds.runs.launch")}</Link>
        </EmptyState>
      ) : (
        <div className="grid gap-x-10 gap-y-8 xl:grid-cols-2">
          {view.results.map((r) => (
            <Plate key={r.key} className="flex flex-col gap-3">
              <div>
                <h3 className="m-0 text-base font-semibold">{datasetName(r.key)}</h3>
                <p className="m-0 mt-0.5 text-ui text-ink-2">
                  {t(r.n_runs === 1 ? "md.results.one" : "md.results.best", { n: r.n_runs })}{" "}
                  <Link to={`/runs/${r.run_id}`} title={r.title}>
                    {r.metric_name} {fmtMetric(r.best_val)}
                  </Link>
                  {r.test != null && t("md.results.test", { v: fmtMetric(r.test) })}. {r.points.length > 1 && t("md.results.rank", { rank: r.rank, n: r.points.length })}
                </p>
              </div>
              {r.points.length > 1 && (
                <RankList points={r.points} own={view.id} format={fmtMetric} label={t("md.results.aria", { metric: r.metric_name, dataset: datasetName(r.key) })} />
              )}
            </Plate>
          ))}
        </div>
      )}
      {view.n_runs > 0 && (
        <p className="m-0 text-ui">
          <Link to={runsOfModelHref(view.id)}>{view.n_runs === 1 ? t("md.results.allOne") : t("md.results.all", { n: view.n_runs })}</Link>
        </p>
      )}
    </Block>
  );
}

// -- Sheet ---------------------------------------------------------------------------------------

function Facts({ view }: { view: ModelView }) {
  const t = useT();
  return (
    <Block id="facts" title={t("ds.facts.title")}>
      <dl className="m-0 grid grid-cols-1 gap-x-8 gap-y-3 text-ui sm:grid-cols-[minmax(0,max-content)_minmax(0,1fr)]">
        {view.facts.map((f) => (
          <div key={f.key} className="contents">
            <dt className="text-ink-2">{f.label}</dt>
            <dd className="m-0 min-w-0 [overflow-wrap:anywhere] max-sm:-mt-2 max-sm:pb-1">{f.value}</dd>
          </div>
        ))}
        <div className="contents">
          <dt className="text-ink-2">{t("md.facts.weights")}</dt>
          <dd className="m-0 flex min-w-0 flex-col gap-1.5 max-sm:-mt-2 max-sm:pb-1">
            {view.weights.map((w) => (
              <span key={w.tag}>
                {w.label}
                <span className="block text-xs text-ink-2">
                  {w.tag}
                  {w.default && `, ${t("md.facts.default")}`}
                  {w.n_runs > 0 && `, ${w.n_runs === 1 ? t("md.row.run") : t("md.row.runs", { n: w.n_runs })}`}
                </span>
              </span>
            ))}
            {view.weights_note && <span className="max-w-prose">{view.weights_note.replaceAll("`", "")}</span>}
          </dd>
        </div>
        <div className="contents">
          <dt className="text-ink-2">{view.papers.length > 1 ? t("md.facts.papers") : t("md.facts.paper")}</dt>
          <dd className="m-0 flex min-w-0 flex-col gap-1.5 max-sm:-mt-2">
            {view.papers.map((p) => (
              <a key={p.url} href={p.url} target="_blank" rel="noreferrer" className="w-fit">
                {p.title}
                <ExternalLink aria-hidden size={12} strokeWidth={1.6} className="ml-1 inline align-baseline" />
                <span className="sr-only"> {t("nav.newTab")}</span>
                <span className="block text-xs text-ink-2">{p.authors}, {p.year}</span>
              </a>
            ))}
            {view.doc_url && (
              <a href={view.doc_url} target="_blank" rel="noreferrer" className="w-fit">
                {t("md.facts.docs")}
                <ExternalLink aria-hidden size={12} strokeWidth={1.6} className="ml-1 inline align-baseline" />
                <span className="sr-only"> {t("nav.newTab")}</span>
              </a>
            )}
          </dd>
        </div>
      </dl>
    </Block>
  );
}
