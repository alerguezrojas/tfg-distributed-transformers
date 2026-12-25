import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useT } from "../../i18n";
import { api, type HubDetail, type HubLabel } from "../../lib/api";
import { fmtBytes } from "../../lib/explore";
import { fmtInt } from "../../lib/format";
import { classBars, declaredSize, hubPictureUrl, SAMPLES } from "../../lib/hub";
import { Notice } from "../inside/common";
import { Button, buttonClass, Section, Segmented, ShowAllButton, StateText } from "../ui/primitives";
import { License } from "./HubSearch";
import { useFocusOnOpen } from "../../lib/useFocusOnOpen";
import { HubTrain } from "./HubTrain";
import { Facts } from "./parts";

const FIRST_CLASSES = 12;

/** A dataset of Hugging Face from the inside: whether a network could learn from it, its pictures
 * and its classes. Nothing is downloaded until it is asked for at the end. */
export function HubDatasetView({ id, onBack }: { id: string; onBack: () => void }) {
  const t = useT();
  const q = useQuery({ queryKey: ["hub", "dataset", id], queryFn: () => api.hubDataset(id), staleTime: 600_000, retry: false });
  const back = useFocusOnOpen();
  return (
    <article className="flex min-w-0 flex-col gap-5">
      <Button ref={back} type="button" onClick={onBack} className="self-start">
        {t("hub.back")}
      </Button>
      {q.isPending && <p className="m-0 text-ink-2">{t("hub.opening", { id })}</p>}
      {q.error && <Notice>{q.error.message}</Notice>}
      {q.data && <Detail data={q.data} />}
    </article>
  );
}

function Detail({ data }: { data: HubDetail }) {
  const t = useT();
  const [column, setColumn] = useState("");
  const d = data.dataset;
  const labels = data.labels ?? [];
  const label = labels.find((x) => x.column === column) ?? labels[0];
  return (
    <>
      <header className="flex flex-col gap-3">
        <h2 className="display m-0 text-[1.625rem] leading-8 [overflow-wrap:anywhere]">{d.id}</h2>
        {d.description && <p className="m-0 max-w-3xl [overflow-wrap:anywhere]">{d.description}</p>}
        <a href={d.url} target="_blank" rel="noreferrer" className={buttonClass({ className: "self-start" })}>
          {t("hub.page")}
          <span className="sr-only"> {t("nav.newTab")}</span>
        </a>
      </header>
      <div className="grid gap-x-10 gap-y-5 lg:grid-cols-2">
        <div className="flex flex-col gap-2">
          <h3 className="m-0 text-ui font-semibold">{t("hub.fit")}</h3>
          <p className="m-0">
            <StateText tone={data.fit === "labelled" ? "ok" : "warn"}>{t(`hub.fit.${data.fit}`)}</StateText>
          </p>
          <p className="m-0 text-ui text-ink-2">{data.note}</p>
          {!d.license && <p className="m-0 text-ui text-ink-2">{t("hub.noLicense")}</p>}
        </div>
        <Facts rows={facts(data, label, t)} />
      </div>
      {data.split && data.fit !== "no_images" && <Samples id={d.id} column={label?.column} />}
      {label && (
        <Section title={t("hub.classes")} description={<>{t(data.partial ? "hub.classes.partial" : "hub.classes.of", { split: data.split })}</>}>
          {labels.length > 1 && (
            <Segmented label={t("hub.column")} options={labels.map((x) => ({ value: x.column, label: x.column }))} value={label.column} onChange={setColumn} className="self-start" />
          )}
          <Classes key={label.column} label={label} />
        </Section>
      )}
      {label && <HubTrain key={`train-${label.column}`} id={d.id} label={label} />}
    </>
  );
}

function facts(data: HubDetail, label: HubLabel | undefined, t: ReturnType<typeof useT>): [string, React.ReactNode][] {
  const d = data.dataset;
  const splits = data.splits ?? [];
  const total = splits.reduce((n, s) => n + s.images, 0);
  const width = data.width && (data.width[0] === data.width[1] ? `${fmtInt(data.width[0])} px` : t("hub.width.range", { from: fmtInt(data.width[0]), to: fmtInt(data.width[1]) }));
  return [
    total > 0 ? [t("hub.fact.rows"), fmtInt(total)] : [t("hub.fact.size"), declaredSize(d)],
    ...(splits.length > 1 ? [[t("hub.fact.splits"), splits.map((s) => `${s.name} ${fmtInt(s.images)}`).join(", ")] as [string, string]] : []),
    ...(label ? [[t("hub.fact.classes"), fmtInt(label.n_classes)] as [string, string]] : []),
    ...(width ? [[t("hub.fact.width"), width] as [string, string]] : []),
    ...(data.bytes ? [[t("hub.fact.bytes"), fmtBytes(data.bytes)] as [string, string]] : []),
    ...((data.configs ?? 0) > 1 ? [[t("hub.fact.config"), t("hub.config", { name: data.config ?? "", n: data.configs ?? 0 })] as [string, string]] : []),
    [t("ex.fact.license"), <License key="l" d={d} />],
    [t("hub.fact.downloads"), fmtInt(d.downloads)],
    [t("hub.fact.updated"), d.updated],
  ];
}

function Samples({ id, column }: { id: string; column: string | undefined }) {
  const t = useT();
  const q = useQuery({ queryKey: ["hub", "samples", id], queryFn: () => api.hubSamples(id), staleTime: 600_000, retry: false });
  const [failed, setFailed] = useState<number[]>([]);
  const shown = q.data?.samples.filter((s) => !failed.includes(s.k)) ?? [];
  return (
    <Section title={t("hub.samples")} description={<>{q.data && t(q.data.spread ? "hub.samples.note" : "hub.samples.first")}</>}>
      {q.error || (q.data && shown.length === 0) ? (
        <p className="m-0 text-ink-2">{t("hub.samples.none")}</p>
      ) : (
        <ul aria-label={t("hub.samples")} aria-busy={q.isPending} className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(8.5rem,1fr))] gap-3 p-0">
          {q.isPending
            ? Array.from({ length: SAMPLES }, (_, k) => <li key={k} className="aspect-square rounded-lg bg-surface-2" />)
            : shown.map((s) => {
                const name = column ? (s.labels[column] ?? "") : "";
                return (
                  <li key={s.k} className="min-w-0">
                    <img src={hubPictureUrl(id, s.k, true)} alt={name || t("hub.sample", { n: s.k + 1 })} loading="lazy" decoding="async" onError={() => setFailed((f) => [...f, s.k])} className="aspect-square w-full rounded-lg bg-surface-2 object-cover" />
                    {name && (
                      <p aria-hidden title={name} className="m-0 mt-1.5 truncate text-ui text-ink-2">
                        {name}
                      </p>
                    )}
                  </li>
                );
              })}
        </ul>
      )}
    </Section>
  );
}

function Classes({ label }: { label: HubLabel }) {
  const t = useT();
  const [all, setAll] = useState(false);
  const bars = classBars(label);
  const counted = bars.some((b) => b.count != null);
  return (
    <div className="flex flex-col gap-3">
      {!counted && <p className="m-0 text-ui text-ink-2">{t("hub.classes.noCounts")}</p>}
      <ul aria-label={t("hub.classes")} className="m-0 flex list-none flex-col gap-2 p-0 text-ui">
        {(all ? bars : bars.slice(0, FIRST_CLASSES)).map((b, k) => (
          <li key={`${b.name}-${k}`} className="grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)_3.5rem] sm:grid-cols-[14rem_minmax(0,1fr)_4rem] items-center gap-3">
            <span className="truncate" title={b.name}>
              {b.name}
            </span>
            <span aria-hidden className="h-2 min-w-0">
              {b.count != null && <span className="block h-full rounded-full bg-accent" style={{ width: `${Math.max(b.share * 100, b.count > 0 ? 0.5 : 0)}%` }} />}
            </span>
            <span className="tnum text-right text-ink-2">{b.count == null ? "" : fmtInt(b.count)}</span>
          </li>
        ))}
      </ul>
      {all && label.n_classes > bars.length && <p className="m-0 text-ui text-ink-2">{t("hub.classes.more", { n: fmtInt(label.n_classes - bars.length) })}</p>}
      {bars.length > FIRST_CLASSES && <ShowAllButton expanded={all} total={bars.length} onToggle={() => setAll(!all)} />}
    </div>
  );
}
