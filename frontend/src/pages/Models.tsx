import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { Page } from "../components/Layout";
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

/** The catalogue: every network with a sheet, drawn at the same scale so they compare at a glance. */
export function ModelsPage() {
  const t = useT();
  const [search, setSearch] = useSearchParams();
  const q = useQuery({ queryKey: ["models"], queryFn: api.models });
  const asked = search.get("order");
  const order = ORDERS.find((o) => o.value === asked)?.value ?? "family";
  const text = search.get("q") ?? "";
  // The order and the search live in the address, so a view can be shared.
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(search);
    if (value) next.set(key, value);
    else next.delete(key);
    setSearch(next, { replace: true });
  };
  const family = new Map(q.data?.families.map((f) => [f.key, f.label]));
  const rows = (q.data?.models ?? []).filter((r) => matches(text, [r.id, modelName(r.id), r.headline, family.get(r.family) ?? ""]));
  return (
    <Page className="flex flex-col gap-4">
      <PageHead title={t("md.index.title")} help={t("md.index.lead")}>
        <Input
          type="search"
          aria-label={t("md.index.search")}
          placeholder={t("md.index.search")}
          value={text}
          onChange={(e) => set("q", e.target.value)}
          className="w-full sm:w-80"
        />
      </PageHead>
      {q.isPending && <p className="text-ink-2">{t("md.index.loading")}</p>}
      {q.error && <Notice>{t("md.index.loadError", { message: q.error.message })}</Notice>}
      {q.data && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-3">
            <SilhouetteKey />
            <Segmented label={t("md.order.label")} options={ORDERS.map((o) => ({ value: o.value, label: t(o.label) }))} value={order} onChange={(v) => set("order", v === "family" ? "" : v)} />
          </div>
          {order === "family" ? (
            q.data.families
              .map((f) => ({ f, own: rows.filter((r) => r.family === f.key) }))
              .filter(({ own }) => own.length > 0)
              .map(({ f, own }) => (
                <Section key={f.key} title={f.label} description={f.idea}>
                  <Cards rows={own} />
                </Section>
              ))
          ) : (
            <Cards rows={ordered(rows, order)} />
          )}
          {rows.length === 0 && <p className="m-0 text-ink-2">{t("md.index.noMatch", { text })}</p>}
          <p className="m-0 max-w-3xl text-ui text-ink-2">
            {t("md.index.note")} {q.data.unnamed_runs > 0 && t("md.index.unnamed", { n: q.data.unnamed_runs })}{" "}
            {q.data.other_runs > 0 && t("md.index.other", { n: q.data.other_runs })}
          </p>
        </>
      )}
    </Page>
  );
}

function Cards({ rows }: { rows: ModelRow[] }) {
  return (
    <ul className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(min(100%,19rem),1fr))] gap-4 p-0">
      {rows.map((r) => (
        <li key={r.id} className="flex">
          <ModelCard row={r} />
        </li>
      ))}
    </ul>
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
