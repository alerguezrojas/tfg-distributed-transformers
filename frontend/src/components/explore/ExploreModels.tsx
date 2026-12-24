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
import { Button, Section, Segmented } from "../ui/primitives";
import { DownloadAction, useCanWrite, WriteNotice } from "./DownloadAction";
import { ExploreFamilies, FamilyHead } from "./ExploreFamilies";
import { Outline } from "./Outline";
import { CardGrid, Facts } from "./parts";

const PAGE = 24;

type Show = "families" | "advice";

/** The networks of timm: every family with its outline, or shelves of recommendations with the map of them
 * all. With a search or inside a family, its networks take their place. */
export function ExploreModels({ text, family, show, onSearch, onFamily, onShow }: Props) {
  const t = useT();
  if (family) {
    return (
      <>
        <FamilyHead key={family} family={family} onBack={() => onFamily("")} />
        <Networks text={text} family={family} />
      </>
    );
  }
  return (
    <>
      <Segmented
        label={t("fam.show")} value={show} onChange={onShow} className="self-start"
        options={[{ value: "families", label: t("fam.show.families") }, { value: "advice", label: t("fam.show.advice") }]}
      />
      {show === "advice" ? (
        <Advice text={text} onSearch={onSearch} />
      ) : (
        <>
          <ExploreFamilies text={text} onOpen={onFamily} />
          {text.trim() && <Networks text={text} />}
        </>
      )}
    </>
  );
}

interface Props {
  text: string;
  /** The open family, or "". */
  family: string;
  show: Show;
  onSearch: (text: string) => void;
  onFamily: (key: string) => void;
  onShow: (show: Show) => void;
}

function Networks({ text, family }: { text: string; family?: string }) {
  const { can, why } = useCanWrite();
  return (
    <>
      <WriteNotice why={why} />
      <Results text={text} family={family} canWrite={can} />
    </>
  );
}

function Advice({ text, onSearch }: { text: string; onSearch: (text: string) => void }) {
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

function Results({ text, family = "", canWrite }: { text: string; family?: string; canWrite: boolean }) {
  const t = useT();
  const asked = useDebounced(text.trim(), 250);
  const q = useInfiniteQuery({
    queryKey: ["explore", "search", family, asked],
    queryFn: ({ pageParam }) => api.searchModels(asked, PAGE, pageParam, family),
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
      <Cards label={t("ex.found.list")} models={q.data.pages.flatMap((p) => p.models)} canWrite={canWrite} known={!!family} />
      {q.hasNextPage && (
        <Button className="self-center" disabled={q.isFetchingNextPage} onClick={() => void q.fetchNextPage()}>
          {t("ex.more")}
        </Button>
      )}
    </Section>
  );
}

function Cards({ label, models, canWrite, dated, known }: CardOptions & { label: string; models: ExploreModel[] }) {
  return (
    <CardGrid label={label}>
      {models.map((m) => (
        <li key={m.name} className="flex">
          <ModelCard m={m} canWrite={canWrite} dated={dated} known={known} />
        </li>
      ))}
    </CardGrid>
  );
}

interface CardOptions {
  canWrite: boolean;
  /** Its date is what puts it here. */
  dated?: boolean;
  /** Its family has already been explained above. */
  known?: boolean;
}

function ModelCard({ m, canWrite, dated, known }: CardOptions & { m: ExploreModel }) {
  const t = useT();
  return (
    <article className="panel flex min-w-0 flex-1 flex-col gap-3 p-5">
      <Outline outline={m.outline} />
      <div>
        <h3 className="display m-0 text-[1.3125rem] leading-7 [overflow-wrap:anywhere]">{modelName(m.name)}</h3>
        <a href={m.url} target="_blank" rel="noreferrer" aria-label={t("ex.md.page", { name: m.name })} className="text-xs [overflow-wrap:anywhere]">
          {m.name}
        </a>
      </div>
      {!known && <p className="m-0 text-ui text-ink-2">{m.idea ? `${m.idea}.` : m.family_label}</p>}
      {m.reason && <p className="m-0 text-ui">{m.reason}.</p>}
      {!m.checked && <p className="m-0 text-ui text-ink-2">{t("ex.md.unchecked")}</p>}
      <Facts
        rows={[
          dated ? [t("ex.fact.published"), fmtDay(m.created)] : [t("ex.fact.top1"), m.top1 == null ? t("ex.noTop1") : t("ex.top1At", { top1: fmtInt(m.top1, 1), px: m.top1_px ?? m.img_size })],
          [t("ex.fact.params"), t("ex.millions", { n: fmtInt(m.params_m, 1) })],
          [t("hub.fact.downloads"), fmtInt(m.downloads)],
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
