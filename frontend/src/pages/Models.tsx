import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Page } from "../components/Layout";
import { CatalogTabs, useCatalogView } from "../components/explore/CatalogTabs";
import { ExploreModels } from "../components/explore/ExploreModels";
import { CardGrid } from "../components/explore/parts";
import { Notice } from "../components/inside/common";
import { Silhouette, SilhouetteKey } from "../components/model/Silhouette";
import { Input, PageHead, Section, Segmented } from "../components/ui/primitives";
import { useT } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { api, type ModelRow } from "../lib/api";
import { depthOf, fmtShort, modelHref, ordered, type ModelOrder } from "../lib/models";
import { modelName } from "../lib/names";
import { matches } from "../lib/search";

const ORDERS: readonly { value: ModelOrder; label: MessageKey }[] = [
  { value: "family", label: "md.order.family" },
  { value: "params", label: "md.order.params" },
  { value: "gflops", label: "md.order.gflops" },
];

/** Models: every network with a sheet, drawn at the same scale, or what there is to try in timm. */
export function ModelsPage() {
  const t = useT();
  // The view, the order and the search live in the address, so a view can be shared.
  const { explore, text, search, set, patch } = useCatalogView();
  const order = ORDERS.find((o) => o.value === search.get("order"))?.value ?? "family";
  const label = t(explore ? "ex.md.search" : "md.index.search");
  return (
    <Page className="flex flex-col gap-4">
      <PageHead title={t("md.index.title")} help={t(explore ? "ex.md.lead" : "md.index.lead")} tabs={<CatalogTabs explore={explore} set={set} />}>
        <Input type="search" aria-label={label} placeholder={label} value={text} onChange={(e) => set("q", e.target.value)} className="w-full sm:w-80" />
      </PageHead>
      {explore ? (
        <ExploreModels
          text={text} family={search.get("family") ?? ""} show={search.get("show") === "advice" ? "advice" : "families"}
          onSearch={(name) => patch({ q: name })} onFamily={(family) => patch({ family, q: "" }, true)} onShow={(v) => patch({ show: v === "advice" ? v : "", q: "" })}
        />
      ) : <ProjectModels text={text} order={order} onOrder={(v) => set("order", v === "family" ? "" : v)} />}
    </Page>
  );
}

function ProjectModels({ text, order, onOrder }: { text: string; order: ModelOrder; onOrder: (order: ModelOrder) => void }) {
  const t = useT();
  const q = useQuery({ queryKey: ["models"], queryFn: api.models });
  if (q.isPending) return <p className="text-ink-2">{t("md.index.loading")}</p>;
  if (q.error) return <Notice>{t("md.index.loadError", { message: q.error.message })}</Notice>;
  const family = new Map(q.data.families.map((f) => [f.key, f.label]));
  const rows = q.data.models.filter((r) => matches(text, [r.id, modelName(r.id), r.headline, family.get(r.family) ?? ""]));
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-3">
        <SilhouetteKey />
        <Segmented label={t("md.order.label")} options={ORDERS.map((o) => ({ value: o.value, label: t(o.label) }))} value={order} onChange={onOrder} />
      </div>
      {order === "family" ? (
        q.data.families
          .map((f) => ({ f, own: rows.filter((r) => r.family === f.key) }))
          .filter(({ own }) => own.length > 0)
          .map(({ f, own }) => (
            <Section key={f.key} title={f.label} description={f.idea}>
              <Cards label={f.label} rows={own} />
            </Section>
          ))
      ) : (
        <Cards label={t("md.index.title")} rows={ordered(rows, order)} />
      )}
      {rows.length === 0 && <p className="m-0 text-ink-2">{t("md.index.noMatch", { text })}</p>}
      <p className="m-0 max-w-3xl text-ui text-ink-2">
        {t("md.index.note")} {q.data.unnamed_runs > 0 && t("md.index.unnamed", { n: q.data.unnamed_runs })}{" "}
        {q.data.other_runs > 0 && t("md.index.other", { n: q.data.other_runs })}
      </p>
    </>
  );
}

function Cards({ label, rows }: { label: string; rows: ModelRow[] }) {
  return (
    <CardGrid label={label}>
      {rows.map((r) => (
        <li key={r.id} className="flex">
          <ModelCard row={r} />
        </li>
      ))}
    </CardGrid>
  );
}

function ModelCard({ row }: { row: ModelRow }) {
  const t = useT();
  const facts = [
    [t("md.col.params"), `${fmtShort(row.params_m)} M`],
    [t("md.col.gflops"), `${fmtShort(row.gflops)} G${row.img_size === 224 ? "" : ` ${t("md.row.at", { px: row.img_size })}`}`],
    [t("md.col.view"), row.full_view ? t("md.row.view", { n: row.full_view, total: depthOf(row.stages) }) : t("md.row.never")],
  ] as const;
  return (
    <article className="panel relative flex min-w-0 flex-1 flex-col gap-4 p-5 hover:bg-surface-2">
      {/* The same scale in every card, so two networks compare at a glance. */}
      <div className="flex h-[74px] items-center overflow-hidden">
        <Silhouette stages={row.stages} step={4} half={36} className="max-w-full" />
      </div>
      <div>
        <h3 className="display m-0 text-[1.3125rem] leading-7" title={row.id}>
          <Link to={modelHref(row.id)} className="text-ink after:absolute after:inset-0 hover:text-ink hover:no-underline">
            {modelName(row.id)}
          </Link>
        </h3>
        <p className="m-0 mt-1 text-ui text-ink-2">{row.headline}</p>
      </div>
      <dl className="m-0 mt-auto text-ui">
        {facts.map(([name, value]) => (
          <div key={name} className="flex justify-between gap-4 border-t border-rule py-1.5">
            <dt className="text-ink-2">{name}</dt>
            <dd className="tnum m-0 text-right">{value}</dd>
          </div>
        ))}
        <div className="flex justify-between gap-4 border-t border-rule pt-1.5">
          <dt className="text-ink-2">{t("nav.runs")}</dt>
          <dd className="tnum m-0">{row.n_runs || t("md.row.noRuns")}</dd>
        </div>
      </dl>
    </article>
  );
}
