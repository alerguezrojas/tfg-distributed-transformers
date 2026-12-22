import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Page } from "../components/Layout";
import { ExploreDatasets } from "../components/explore/ExploreDatasets";
import { CatalogTabs, useCatalogView } from "../components/explore/CatalogTabs";
import { CardGrid } from "../components/explore/parts";
import { Notice } from "../components/inside/common";
import { Input, PageHead } from "../components/ui/primitives";
import { useT } from "../i18n";
import { api, type DatasetRow } from "../lib/api";
import { classCount, datasetHref, exampleUrl, sizeLine, taskKey } from "../lib/datasets";
import { datasetName, modelName } from "../lib/names";
import { blankZoom } from "../lib/blank";
import { matches } from "../lib/search";
import { fmtMetric } from "../lib/utils";

/** Datasets: a card per dataset of the project, with or without runs, or what there is to try. */
export function DatasetsPage() {
  const t = useT();
  const { explore, text, set } = useCatalogView();
  return (
    <Page className="flex flex-col gap-5">
      <PageHead title={t("ds.index.title")} help={t(explore ? "ex.ds.lead" : "ds.index.lead")} tabs={<CatalogTabs explore={explore} set={set} />}>
        <Input
          type="search"
          aria-label={t("ds.index.search")}
          placeholder={t("ds.index.search")}
          value={text}
          onChange={(e) => set("q", e.target.value)}
          className="w-full sm:w-80"
        />
      </PageHead>
      {explore ? <ExploreDatasets text={text} /> : <ProjectDatasets text={text} />}
    </Page>
  );
}

function ProjectDatasets({ text }: { text: string }) {
  const t = useT();
  const q = useQuery({ queryKey: ["datasets"], queryFn: api.datasets });
  if (q.isPending) return <p className="text-ink-2">{t("ds.index.loading")}</p>;
  if (q.error) return <Notice>{t("ds.index.loadError", { message: q.error.message })}</Notice>;
  // What can be downloaded and nobody has used yet lives in Explore.
  const own = q.data.filter((d) => !d.downloadable || d.present || d.n_runs > 0);
  const shown = own.filter((d) => matches(text, [d.name, datasetName(d.name), d.headline, t(taskKey(d.task, d.ordinal)), d.metric_name]));
  return shown.length === 0 ? (
    <p className="m-0 text-ink-2">{t("ds.index.noMatch", { text })}</p>
  ) : (
    <CardGrid label={t("ds.index.list")}>
      {shown.map((d) => (
        <li key={d.name} className="flex">
          <DatasetCard row={d} />
        </li>
      ))}
    </CardGrid>
  );
}

function DatasetCard({ row }: { row: DatasetRow }) {
  const t = useT();
  return (
    <article className="panel relative flex min-w-0 flex-1 flex-col overflow-hidden hover:bg-surface-2">
      <Pictures row={row} />
      <div className="flex flex-1 flex-col gap-3 p-5">
        <div>
          <h2 className="display m-0 text-[1.3125rem] leading-7" title={row.name}>
            {/* The link covers the card; the link to the best run stays above it. */}
            <Link to={datasetHref(row.name)} className="text-ink after:absolute after:inset-0 hover:text-ink hover:no-underline">
              {datasetName(row.name)}
            </Link>
          </h2>
          <p className="m-0 mt-1 text-ui text-ink-2">{row.headline}</p>
        </div>
        <div className="mt-auto border-t border-rule pt-3 text-ui">
          <p className="m-0">
            {t(taskKey(row.task, row.ordinal))}
            {row.task !== "binary" && `, ${classCount(row.n_classes)}`}
          </p>
          <p className="m-0 text-ink-2">{sizeLine(row.sizes) || t("ds.card.noSizes")}</p>
          {row.external && <p className="m-0 text-ink-2">{t("ds.external")}</p>}
        </div>
        <div className="border-t border-rule pt-3 text-ui">
          {row.best ? (
            <>
              <p className="tnum m-0 font-medium">{t("ds.card.best", { value: fmtMetric(row.best.best_val), metric: row.best.metric_name })}</p>
              <p className="m-0">
                <Link to={`/runs/${row.best.run_id}`} title={row.best.model || row.best.title} className="relative">
                  {t("ds.card.bestOf", { model: row.best.model ? modelName(row.best.model) : t("names.unknownModel"), n: row.best.n_runs })}
                </Link>
              </p>
            </>
          ) : (
            <>
              <p className="m-0 text-ink-2">{row.n_runs > 0 ? t("ds.card.runs", { n: row.n_runs }) : t("ds.card.noRuns")}</p>
              <p className="m-0 text-ink-2">{t("ds.card.metric", { metric: row.metric_name })}</p>
            </>
          )}
        </div>
      </div>
    </article>
  );
}

const PICTURES = 4;

/** Real examples of its first classes; without the data here (or its pictures), it says so. */
function Pictures({ row }: { row: DatasetRow }) {
  const t = useT();
  const [failed, setFailed] = useState<number[]>([]);
  const n = Math.min(PICTURES, row.task === "binary" ? 2 : row.n_classes);
  const left = Array.from({ length: n }, (_, k) => k).filter((k) => !failed.includes(k));
  if (!row.present || left.length === 0) {
    return <p className="m-0 flex h-32 items-end bg-surface-2 px-5 pb-3 text-ui text-ink-2">{t(row.present ? "ds.card.noPictures" : "ds.notHere")}</p>;
  }
  return (
    <div aria-hidden className="flex h-32 gap-px bg-surface-2">
      {left.map((k) => (
        <Picture key={k} src={exampleUrl(row.name, k)} onError={() => setFailed((f) => [...f, k])} />
      ))}
    </div>
  );
}

/** One picture filling its cell. A mosaic with few tiles is blank under them: it is brought closer,
 * so that the card shows the tissue and not the blank. */
function Picture({ src, onError }: { src: string; onError: () => void }) {
  const [zoom, setZoom] = useState(1);
  return (
    <span className="block h-full min-w-0 flex-1 overflow-hidden">
      <img
        src={src}
        alt=""
        loading="lazy"
        decoding="async"
        onError={onError}
        onLoad={(e) => setZoom(zoomOf(e.currentTarget))}
        className="h-full w-full origin-top-left object-cover"
        style={zoom > 1 ? { transform: `scale(${zoom})`, objectPosition: "0 0" } : undefined}
      />
    </span>
  );
}

const SAMPLE = 48;

/** How much closer to look: 1 unless the lower half (or more) of the picture is blank. */
function zoomOf(img: HTMLImageElement): number {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = SAMPLE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return 1;
  ctx.drawImage(img, 0, 0, SAMPLE, SAMPLE);
  return blankZoom(ctx.getImageData(0, 0, SAMPLE, SAMPLE).data, SAMPLE);
}
