import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type BestRun, type RunRow } from "../../lib/api";
import { exampleUrl } from "../../lib/datasets";
import { LIVE_MS } from "../../lib/live";
import { datasetName, modelName } from "../../lib/names";
import { linePoints, scoresOf, splitTitle, type Score } from "../../lib/runs";
import { cn, fmtDate, fmtMetric } from "../../lib/utils";
import { Picture } from "../dataset/Picture";

/** The datasets of the runs, each with its best result and how it got there; pressing one leaves only
 * its runs in the list, and pressing it again brings all back. */
export function DatasetCards({ runs, live, chosen, onChoose }: { runs: RunRow[]; live: boolean; chosen: string; onChoose: (dataset: string) => void }) {
  const t = useT();
  // A run that finishes while this page is open can become the best: ask again at the pace of the runs.
  const { data } = useQuery({ queryKey: ["runs-best"], queryFn: api.bestRuns, refetchInterval: live ? LIVE_MS : false, retry: false });
  const { data: datasets } = useQuery({ queryKey: ["datasets"], queryFn: api.datasets, staleTime: 300_000, retry: false });
  if (!data?.length) return null;
  return (
    <section aria-labelledby="runs-best-title">
      <h2 id="runs-best-title" className="sr-only">
        {t("runs.best.title")}
      </h2>
      <ul className="m-0 grid list-none grid-cols-[repeat(auto-fit,minmax(min(100%,10.5rem),1fr))] gap-3 p-0 max-xl:grid-cols-3 max-sm:grid-cols-2">
        {data.map((b) => {
          const card = datasets?.find((d) => d.name === b.dataset);
          return (
            <li key={b.dataset} className="flex min-w-0">
              <DatasetCard best={b} runs={runs} picture={card?.present ? exampleUrl(b.dataset, Math.floor(card.n_classes / 2)) : null} on={chosen === b.dataset} onChoose={() => onChoose(chosen === b.dataset ? "" : b.dataset)} />
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function DatasetCard({ best: b, runs, picture, on, onChoose }: { best: BestRun; runs: RunRow[]; picture: string | null; on: boolean; onChoose: () => void }) {
  const t = useT();
  const [failed, setFailed] = useState(false);
  const scores = useMemo(() => scoresOf(runs, b.dataset, b.metric_name), [runs, b.dataset, b.metric_name]);
  const count = b.n_without_metric ? t("runs.best.ofSkipped", { n: b.n_runs, k: b.n_without_metric, metric: b.metric_name }) : b.n_runs === 1 ? t("runs.best.one") : t("runs.best.of", { n: b.n_runs });
  return (
    <article className={cn("panel relative flex min-w-0 flex-1 flex-col overflow-hidden outline-offset-[-2px] hover:bg-surface-2", on && "outline-2 outline-ink")}>
      <div aria-hidden className="flex h-20 bg-surface-2">
        {picture && !failed && <Picture src={picture} onError={() => setFailed(true)} />}
      </div>
      <div className="flex flex-1 flex-col px-3.5 pt-3 pb-3">
        <h3 className="m-0 text-ui font-medium" title={b.dataset}>
          {/* The button covers the card; the link to the best run stays above it. */}
          <button type="button" aria-pressed={on} onClick={onChoose} className="cursor-pointer text-left after:absolute after:inset-0">
            {datasetName(b.dataset)}
          </button>
        </h3>
        <p className="m-0 mt-0.5 flex items-baseline gap-1.5">
          <span className="tnum text-[1.625rem] leading-9 font-medium tracking-tight">{fmtMetric(b.best_val)}</span>
          <span className="text-ui text-ink-2">{b.metric_name}</span>
        </p>
        <p className="m-0 text-ui text-ink-2">
          <Link to={`/runs/${b.run_id}`} title={`${b.model || b.title}, ${fmtDate(b.started_at)}`} className="relative text-ink hover:text-ink hover:underline">
            {b.model ? modelName(b.model) : splitTitle(b.title).name}
          </Link>
          {b.test != null && <span className="tnum">{t("runs.best.test", { value: fmtMetric(b.test) })}</span>}
        </p>
        <History scores={scores} />
        <p className="m-0 text-xs text-ink-2">{count}</p>
        {b.missing_metric && <p className="m-0 text-xs text-ink-2">{t("runs.best.fallback", { missing: b.missing_metric, metric: b.metric_name })}</p>}
      </div>
    </article>
  );
}

const W = 160;
const H = 36;

/** Every run of the dataset as a point, in the order they were made, and the record as it went up. */
function History({ scores }: { scores: Score[] }) {
  const t = useT();
  if (scores.length < 2) return <div className="mt-auto h-11" />;
  const at = linePoints(scores.map((s) => s.value), W, H);
  let line = "";
  scores.forEach((s, i) => {
    const [x, y] = at[i]!;
    if (i === 0) line = `M${x} ${y}`;
    else if (s.record) line += `H${x}V${y}`;
  });
  line += `H${at.at(-1)![0]}`;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="mt-auto h-11 w-full overflow-visible pt-2" role="img" aria-label={t("runs.best.history", { n: scores.length })}>
      <path d={at.map(([x, y]) => `M${x} ${y}h0`).join("")} className="stroke-ink-2/45" strokeWidth={3} strokeLinecap="round" vectorEffect="non-scaling-stroke" />
      <path d={line} fill="none" className="stroke-accent" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
