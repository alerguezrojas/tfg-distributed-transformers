import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { Silhouette, SilhouetteKey } from "../components/model/Silhouette";
import { PageTitle, Section, Segmented } from "../components/ui/primitives";
import { useT } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { api, type ModelRow } from "../lib/api";
import { axisLabels, depthOf, fmtShort, logAxis, logPos, modelHref, ordered, type ModelOrder } from "../lib/models";
import { modelName } from "../lib/names";
import { cn } from "../lib/utils";

const ORDERS: readonly { value: ModelOrder; label: MessageKey }[] = [
  { value: "family", label: "md.order.family" },
  { value: "params", label: "md.order.params" },
  { value: "gflops", label: "md.order.gflops" },
];

// Name, silhouette, parameters, operations, whole view and runs: the same columns in every family.
const COLS = "grid grid-cols-1 gap-x-6 gap-y-3 sm:grid-cols-[minmax(0,1fr)_168px] lg:grid-cols-[minmax(0,1fr)_168px_112px_112px_104px]";

type Axis = ReturnType<typeof logAxis>;

/** The catalogue: every network with a sheet, drawn at the same scale so they compare at a glance. */
export function ModelsPage() {
  const t = useT();
  const [search, setSearch] = useSearchParams();
  const q = useQuery({ queryKey: ["models"], queryFn: api.models });
  const asked = search.get("order");
  const order = ORDERS.find((o) => o.value === asked)?.value ?? "family";
  const onOrder = (value: ModelOrder) => {
    const next = new URLSearchParams(search);
    if (value === "family") next.delete("order");
    else next.set("order", value);
    setSearch(next, { replace: true });
  };
  const rows = q.data?.models ?? [];
  const params = rows.length ? logAxis(rows.map((r) => r.params_m)) : null;
  const gflops = rows.length ? logAxis(rows.map((r) => r.gflops)) : null;
  return (
    <Page className="flex flex-col gap-8">
      <header className="flex flex-col gap-1.5">
        <PageTitle>{t("md.index.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">{t("md.index.lead")}</p>
      </header>
      {q.isPending && <p className="text-ink-2">{t("md.index.loading")}</p>}
      {q.error && <Notice>{t("md.index.loadError", { message: q.error.message })}</Notice>}
      {q.data && params && gflops && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-3">
            <SilhouetteKey />
            <Segmented label={t("md.order.label")} options={ORDERS.map((o) => ({ value: o.value, label: t(o.label) }))} value={order} onChange={onOrder} />
          </div>
          {order === "family" ? (
            q.data.families.map((f, i) => (
              <Section key={f.key} title={f.label} description={f.idea}>
                <div>
                  {i === 0 && <Head params={params} gflops={gflops} />}
                  <List rows={rows.filter((r) => r.family === f.key)} params={params} gflops={gflops} />
                </div>
              </Section>
            ))
          ) : (
            <div>
              <Head params={params} gflops={gflops} />
              <List rows={ordered(rows, order)} params={params} gflops={gflops} />
            </div>
          )}
          <p className="m-0 max-w-3xl text-ui text-ink-2">
            {t("md.index.note")} {q.data.unnamed_runs > 0 && t("md.index.unnamed", { n: q.data.unnamed_runs })}{" "}
            {q.data.other_runs > 0 && t("md.index.other", { n: q.data.other_runs })}
          </p>
        </>
      )}
    </Page>
  );
}

function Head({ params, gflops }: { params: Axis; gflops: Axis }) {
  const t = useT();
  return (
    <div aria-hidden className={cn(COLS, "narrow border-b border-ink pb-1 text-xs font-medium text-ink-2 max-sm:hidden")}>
      <span className="self-end">{t("md.col.model")}</span>
      <span className="self-end">{t("md.col.outline")}</span>
      <AxisHead title={t("md.col.params")} axis={params} />
      <AxisHead title={t("md.col.gflops")} axis={gflops} />
      <span className="self-end text-right max-lg:hidden">{t("md.col.view")}</span>
    </div>
  );
}

function AxisHead({ title, axis }: { title: string; axis: Axis }) {
  return (
    <span className="max-lg:hidden">
      {title}
      <span className="relative mt-0.5 block h-4 text-[11px] font-normal tabular-nums">
        {axisLabels(axis.ticks).map((v) => (
          <span
            key={v}
            className={cn("absolute", v === axis.lo ? "" : v === axis.hi ? "-translate-x-full" : "-translate-x-1/2")}
            style={{ left: `${logPos(v, axis.lo, axis.hi) * 100}%` }}
          >
            {v}
          </span>
        ))}
      </span>
    </span>
  );
}

function List({ rows, params, gflops }: { rows: ModelRow[]; params: Axis; gflops: Axis }) {
  return (
    <ul className="m-0 flex list-none flex-col p-0">
      {rows.map((r) => (
        <Row key={r.id} row={r} params={params} gflops={gflops} />
      ))}
    </ul>
  );
}

function Row({ row, params, gflops }: { row: ModelRow; params: Axis; gflops: Axis }) {
  const t = useT();
  const depth = depthOf(row.stages);
  return (
    <li className={cn(COLS, "items-center border-b border-rule-soft py-3 last:border-b-0")}>
      <div className="min-w-0">
        <h3 className="m-0 text-base font-semibold" title={row.id}>
          <Link to={modelHref(row.id)} className="text-ink hover:underline">
            {modelName(row.id)}
          </Link>
          <span className="ml-2 text-ui font-normal text-ink-2">{row.n_runs === 1 ? t("md.row.run") : row.n_runs > 0 ? t("md.row.runs", { n: row.n_runs }) : t("md.row.noRuns")}</span>
        </h3>
        <p className="m-0 mt-0.5 max-w-prose text-ui text-ink-2">{row.headline}</p>
      </div>
      <Silhouette stages={row.stages} step={4} half={26} className="max-w-full" />
      <Dot title={t("md.col.params")} text={`${fmtShort(row.params_m)} M`} value={row.params_m} axis={params} />
      <Dot
        title={t("md.col.gflops")}
        text={`${fmtShort(row.gflops)} G`}
        note={row.img_size === 224 ? undefined : t("md.row.at", { px: row.img_size })}
        value={row.gflops}
        axis={gflops}
      />
      <p className="m-0 text-ui lg:text-right">
        <span className="mr-1.5 text-ink-2 lg:hidden">{t("md.col.view")}</span>
        <span className="tabular-nums">{row.full_view ? t("md.row.view", { n: row.full_view, total: depth }) : t("md.row.never")}</span>
      </p>
    </li>
  );
}

/** A value on the logarithmic axis of its column. */
function Dot({ title, text, note, value, axis }: { title: string; text: string; note?: string; value: number; axis: Axis }) {
  return (
    <div className="text-ui">
      <span className="mr-1.5 text-ink-2 lg:hidden">{title}</span>
      <span className="tabular-nums">{text}</span>
      {note && <span className="ml-1.5 text-xs text-ink-2">{note}</span>}
      <span aria-hidden className="relative mt-1 block h-2.5 max-lg:hidden">
        <span className="absolute inset-x-0 top-1/2 h-px bg-rule" />
        {axis.ticks.map((v) => (
          <span key={v} className="absolute top-[3px] h-1 w-px bg-rule-strong" style={{ left: `${logPos(v, axis.lo, axis.hi) * 100}%` }} />
        ))}
        <span className="absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink" style={{ left: `${logPos(value, axis.lo, axis.hi) * 100}%` }} />
      </span>
    </div>
  );
}
