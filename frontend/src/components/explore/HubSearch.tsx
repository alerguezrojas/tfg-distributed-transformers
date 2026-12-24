import { useQuery } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { useT } from "../../i18n";
import { api, type HubDataset } from "../../lib/api";
import { licenseName } from "../../lib/explore";
import { fmtInt } from "../../lib/format";
import { CARD_PICTURES, declaredSize, hubPictureUrl, TOPICS } from "../../lib/hub";
import { Notice } from "../inside/common";
import { Button, buttonClass, Input, Section } from "../ui/primitives";
import { CardGrid, Facts } from "./parts";

/** The search box of Explore: typing filters what the project can already read, and only the button
 * (or Enter) sends the text to Hugging Face. */
export function HubForm({ text, onType, onSearch }: { text: string; onType: (q: string) => void; onSearch: (q: string) => void }) {
  const t = useT();
  const ready = text.trim().length > 1;
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (ready) onSearch(text.trim());
  };
  return (
    <form role="search" onSubmit={submit} className="flex w-full flex-wrap gap-2 sm:w-auto">
      <Input
        type="search"
        maxLength={80}
        aria-label={t("hub.search")}
        placeholder={t("hub.placeholder")}
        value={text}
        onChange={(e) => onType(e.target.value)}
        className="min-w-0 flex-1 basis-56 sm:w-72 sm:flex-none"
      />
      <Button primary type="submit" disabled={!ready}>
        {t("hub.go")}
      </Button>
    </form>
  );
}

export function HubTopics({ onSearch }: { onSearch: (q: string) => void }) {
  const t = useT();
  return (
    <section aria-label={t("hub.topics")} className="flex flex-col gap-3">
      <ul className="m-0 flex list-none flex-wrap gap-2 p-0">
        {TOPICS.map(([key, query]) => (
          <li key={key}>
            <button type="button" onClick={() => onSearch(query)} className={buttonClass()}>
              {t(key)}
            </button>
          </li>
        ))}
      </ul>
      <p className="m-0 max-w-3xl text-ui text-ink-2">{t("hub.privacy")}</p>
    </section>
  );
}

export function HubResults({ text, onOpen }: { text: string; onOpen: (id: string) => void }) {
  const t = useT();
  const q = useQuery({ queryKey: ["hub", "search", text], queryFn: () => api.hubSearch(text), staleTime: 600_000, retry: false });
  if (q.isPending) return <p className="text-ink-2">{t("hub.searching")}</p>;
  if (q.error) return <Notice>{q.error.message}</Notice>;
  const filed = q.data.datasets.filter((d) => d.classification);
  const rest = q.data.datasets.filter((d) => !d.classification);
  if (q.data.datasets.length === 0) return <p className="m-0 text-ink-2">{t("hub.none", { text })}</p>;
  return (
    <>
      <Shelf title={t("hub.filed")} note={t("hub.filed.note")} datasets={filed} onOpen={onOpen} />
      <Shelf title={t("hub.rest")} note={t("hub.rest.note")} datasets={rest} onOpen={onOpen} />
      <p className="m-0 max-w-3xl text-ui text-ink-2">{t("hub.source")}</p>
    </>
  );
}

function Shelf({ title, note, datasets, onOpen }: { title: string; note: string; datasets: HubDataset[]; onOpen: (id: string) => void }) {
  if (datasets.length === 0) return null;
  return (
    <Section title={title} description={<>{note}</>}>
      <CardGrid label={title}>
        {datasets.map((d) => (
          <li key={d.id} className="flex">
            <HubCard d={d} onOpen={() => onOpen(d.id)} />
          </li>
        ))}
      </CardGrid>
    </Section>
  );
}

function HubCard({ d, onOpen }: { d: HubDataset; onOpen: () => void }) {
  const t = useT();
  const [owner, name] = d.id.includes("/") ? d.id.split("/", 2) : ["", d.id];
  return (
    <article className="panel relative flex min-w-0 flex-1 flex-col overflow-hidden hover:bg-surface-2">
      <CardPictures d={d} />
      <div className="flex flex-1 flex-col gap-3 p-5">
        <div>
          <h3 className="m-0 text-base leading-6 font-medium [overflow-wrap:anywhere]">
            {/* The button covers the card. */}
            <button type="button" onClick={onOpen} className="cursor-pointer text-left after:absolute after:inset-0">
              {name}
            </button>
          </h3>
          {owner && <p className="m-0 text-ui text-ink-2 [overflow-wrap:anywhere]">{owner}</p>}
        </div>
        {d.description && <p className="m-0 line-clamp-3 text-ui [overflow-wrap:anywhere]">{d.description}</p>}
        <Facts
          rows={[
            [t("hub.fact.size"), declaredSize(d)],
            [t("ex.fact.license"), <License key="l" d={d} />],
            [t("hub.fact.downloads"), fmtInt(d.downloads)],
          ]}
        />
      </div>
    </article>
  );
}

export function License({ d }: { d: HubDataset }) {
  const t = useT();
  if (!d.license) return <>{t("ex.noLicense")}</>;
  return (
    <>
      {licenseName(d.license)}
      {d.non_commercial && `, ${t("ex.nonCommercial")}`}
    </>
  );
}

function CardPictures({ d }: { d: HubDataset }) {
  const t = useT();
  const [failed, setFailed] = useState<number[]>([]);
  const [first, setFirst] = useState(false);
  // The first one says whether there are any: a dataset that cannot be looked at is asked once.
  const left = d.gated || failed.includes(0) ? [] : Array.from({ length: first ? CARD_PICTURES : 1 }, (_, k) => k).filter((k) => !failed.includes(k));
  if (left.length === 0) return <p className="m-0 flex h-32 items-end bg-surface-2 px-5 pb-3 text-ui text-ink-2">{t(d.gated ? "hub.gated" : "hub.noPictures")}</p>;
  return (
    <div aria-hidden className="flex h-32 gap-px bg-surface-2">
      {left.map((k) => (
        <img key={k} src={hubPictureUrl(d.id, k)} alt="" loading="lazy" decoding="async" onLoad={() => setFirst(true)} onError={() => setFailed((f) => [...f, k])} className="h-full min-w-0 flex-1 object-cover" />
      ))}
    </div>
  );
}
