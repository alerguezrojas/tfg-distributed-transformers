import { keepPreviousData, useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { useT } from "../../i18n";
import { api, type ExploreModel, type ExploreModels as Catalog } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { useDebounced } from "../../lib/debounce";
import { below, licenseName, mapOption, mapTable, pollMs, trainModelHref } from "../../lib/explore";
import { fmtDay, fmtInt } from "../../lib/format";
import { modelName } from "../../lib/names";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { Notice } from "../inside/common";
import { Button, Section } from "../ui/primitives";
import { DownloadAction, useCanWrite, WriteNotice } from "./DownloadAction";
import { CardGrid, Facts } from "./parts";

const PAGE = 24;

/** The networks of timm: shelves of recommendations, each with its reason, and the map of them all.
 * With a search, the results over the whole library take their place. */
export function ExploreModels({ text, onSearch }: { text: string; onSearch: (text: string) => void }) {
  const t = useT();
  const { can, why } = useCanWrite();
  const q = useQuery({
    queryKey: ["explore", "models"],
    queryFn: api.exploreModels,
    refetchInterval: (s) => pollMs(s.state.data?.shelves.flatMap((x) => x.models.map((m) => m.download)) ?? []),
  });
  if (q.isPending) return <p className="text-ink-2">{t("ex.loading")}</p>;
  if (q.error) return <Notice>{t("ex.loadError", { message: q.error.message })}</Notice>;
  return (
    <>
      <WriteNotice why={why} />
      {text.trim() ? (
        <Results text={text} canWrite={can} />
      ) : (
        <>
          <Map data={q.data} onPick={onSearch} />
          {q.data.shelves.map((s) => (
            <Section key={s.key} title={s.title} description={<>{s.note}</>}>
              <Cards label={s.title} models={s.models} canWrite={can} dated={s.key === "recent"} />
            </Section>
          ))}
        </>
      )}
      <p className="m-0 max-w-3xl text-ui text-ink-2">{t("ex.md.source", { n: fmtInt(q.data.total), date: fmtDay(q.data.built) })}</p>
    </>
  );
}

function Results({ text, canWrite }: { text: string; canWrite: boolean }) {
  const t = useT();
  const asked = useDebounced(text.trim(), 250);
  const q = useInfiniteQuery({
    queryKey: ["explore", "search", asked],
    queryFn: ({ pageParam }) => api.searchModels(asked, PAGE, pageParam),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => (pages.length * PAGE < last.total ? pages.length * PAGE : undefined),
    placeholderData: keepPreviousData,
    refetchInterval: (s) => pollMs(s.state.data?.pages.flatMap((p) => p.models.map((m) => m.download)) ?? []),
  });
  if (q.isPending) return <p className="text-ink-2">{t("ex.loading")}</p>;
  if (q.error) return <Notice>{t("ex.loadError", { message: q.error.message })}</Notice>;
  const total = q.data.pages[0]?.total ?? 0;
  if (total === 0) return <p className="m-0 text-ink-2">{t("md.index.noMatch", { text: asked })}</p>;
  return (
    <Section title={t(total === 1 ? "ex.found.one" : "ex.found.n", { n: fmtInt(total) })} description={<>{t("ex.found.order")}</>}>
      <Cards label={t("ex.found.list")} models={q.data.pages.flatMap((p) => p.models)} canWrite={canWrite} />
      {q.hasNextPage && (
        <Button className="self-center" disabled={q.isFetchingNextPage} onClick={() => void q.fetchNextPage()}>
          {t("ex.more")}
        </Button>
      )}
    </Section>
  );
}

function Cards({ label, models, canWrite, dated }: { label: string; models: ExploreModel[]; canWrite: boolean; dated?: boolean }) {
  return (
    <CardGrid label={label}>
      {models.map((m) => (
        <li key={m.name} className="flex">
          <ModelCard m={m} canWrite={canWrite} dated={dated} />
        </li>
      ))}
    </CardGrid>
  );
}

function ModelCard({ m, canWrite, dated }: { m: ExploreModel; canWrite: boolean; /** Its date is what puts it here. */ dated?: boolean }) {
  const t = useT();
  return (
    <article className="panel flex min-w-0 flex-1 flex-col gap-3 p-5">
      <div>
        <h3 className="display m-0 text-[1.3125rem] leading-7 [overflow-wrap:anywhere]">{modelName(m.name)}</h3>
        <a href={m.url} target="_blank" rel="noreferrer" aria-label={t("ex.md.page", { name: m.name })} className="text-xs [overflow-wrap:anywhere]">
          {m.name}
        </a>
      </div>
      <p className="m-0 text-ui text-ink-2">
        {m.idea ? `${m.idea}.` : m.family_label}
      </p>
      {m.reason && <p className="m-0 text-ui">{m.reason}.</p>}
      {!m.checked && <p className="m-0 text-ui text-ink-2">{t("ex.md.unchecked")}</p>}
      <Facts
        rows={[
          dated ? [t("ex.fact.published"), fmtDay(m.created)] : [t("ex.fact.top1"), m.top1 == null ? t("ex.noTop1") : t("ex.top1At", { top1: fmtInt(m.top1, 1), px: m.top1_px ?? m.img_size })],
          [t("ex.fact.params"), t("ex.millions", { n: fmtInt(m.params_m, 1) })],
          [t("ex.fact.license"), m.license ? `${licenseName(m.license)}${m.non_commercial ? `, ${t("ex.nonCommercial")}` : ""}` : t("ex.noLicense")],
        ]}
      />
      <DownloadAction kind="model" name={m.name} title={m.name} state={m.download} trainHref={trainModelHref(m)} canWrite={canWrite} />
    </article>
  );
}

function Map({ data, onPick }: { data: Catalog; onPick: (name: string) => void }) {
  const t = useT();
  const { dark } = useTheme();
  const option = useMemo(() => mapOption(data, themeFor(dark)), [data, dark]);
  const out = below(data);
  return (
    <ChartCard
      title={t("ex.map.chart")}
      note={`${t("ex.map.note")}${out ? ` ${t("ex.map.out", { n: out })}` : ""}`}
      option={option}
      label={t("ex.map.label", { n: data.points.length })}
      table={mapTable(data)}
      height={360}
      onPick={onPick}
    />
  );
}
