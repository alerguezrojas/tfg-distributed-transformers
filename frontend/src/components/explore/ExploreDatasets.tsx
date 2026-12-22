import { useQuery } from "@tanstack/react-query";
import { useT } from "../../i18n";
import { api, type ExploreDataset } from "../../lib/api";
import { classCount, taskKey } from "../../lib/datasets";
import { pictureUrl, pollMs, trainDatasetHref } from "../../lib/explore";
import { fmtInt } from "../../lib/format";
import { datasetName } from "../../lib/names";
import { matches } from "../../lib/search";
import { Notice } from "../inside/common";
import { Section } from "../ui/primitives";
import { DownloadAction, useCanWrite, WriteNotice } from "./DownloadAction";
import { CardGrid, Facts } from "./parts";

/** Datasets the project can read and does not have yet, grouped by what they are good for. */
export function ExploreDatasets({ text }: { text: string }) {
  const t = useT();
  const { can, why } = useCanWrite();
  const q = useQuery({
    queryKey: ["explore", "datasets"],
    queryFn: api.exploreDatasets,
    refetchInterval: (s) => pollMs(s.state.data?.shelves.flatMap((x) => x.datasets.map((d) => d.download)) ?? []),
  });
  if (q.isPending) return <p className="text-ink-2">{t("ex.loading")}</p>;
  if (q.error) return <Notice>{t("ex.loadError", { message: q.error.message })}</Notice>;
  const shelves = q.data.shelves
    .map((s) => ({ ...s, datasets: s.datasets.filter((d) => matches(text, [d.name, datasetName(d.name), d.headline, d.reason, t(taskKey(d.task, d.ordinal))])) }))
    .filter((s) => s.datasets.length > 0);
  return (
    <>
      <WriteNotice why={why} />
      {!q.data.folder && <Notice>{t("ex.noFolder")}</Notice>}
      {shelves.map((s) => (
        <Section key={s.key} title={s.title} description={<>{s.note}</>}>
          <CardGrid label={s.title}>
            {s.datasets.map((d) => (
              <li key={d.name} className="flex">
                <DatasetCard d={d} canWrite={can && q.data.folder} />
              </li>
            ))}
          </CardGrid>
        </Section>
      ))}
      {shelves.length === 0 && <p className="m-0 text-ink-2">{t("ds.index.noMatch", { text })}</p>}
      <p className="m-0 max-w-3xl text-ui text-ink-2">{t("ex.ds.source")}</p>
    </>
  );
}

function DatasetCard({ d, canWrite }: { d: ExploreDataset; canWrite: boolean }) {
  const t = useT();
  const name = datasetName(d.name);
  return (
    <article className="panel flex min-w-0 flex-1 flex-col overflow-hidden">
      <div aria-hidden className="flex h-32 gap-px bg-surface-2">
        {Array.from({ length: d.pictures }, (_, k) => (
          <img key={k} src={pictureUrl(d.name, k)} alt="" loading="lazy" decoding="async" className="h-full min-w-0 flex-1 object-cover" />
        ))}
      </div>
      <div className="flex flex-1 flex-col gap-3 p-5">
        <div>
          <h3 className="display m-0 text-[1.3125rem] leading-7">{name}</h3>
          <p className="m-0 mt-1 text-ui text-ink-2">{d.headline}</p>
        </div>
        <p className="m-0 text-ui">{d.reason}</p>
        <Facts
          rows={[
            [t("ex.fact.task"), `${t(taskKey(d.task, d.ordinal))}${d.task === "binary" ? "" : `, ${classCount(d.n_classes)}`}`],
            [t("ex.fact.images"), fmtInt(d.n_images)],
            [t("ex.fact.license"), d.license],
          ]}
        />
        <DownloadAction kind="dataset" name={d.name} title={name} state={d.download} trainHref={trainDatasetHref(d.config)} canWrite={canWrite} />
      </div>
    </article>
  );
}
