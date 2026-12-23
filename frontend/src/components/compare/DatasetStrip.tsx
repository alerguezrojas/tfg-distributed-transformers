import { useMemo } from "react";
import { useT } from "../../i18n";
import type { RunRow } from "../../lib/api";
import { datasetName } from "../../lib/names";
import { cn } from "../../lib/utils";
import { DatasetPicture } from "../dataset/DatasetPicture";

/** The datasets with runs, to choose which one is compared: a metric only compares within a dataset. */
export function DatasetStrip({ rows, chosen, onChoose }: { rows: RunRow[]; chosen: string; onChoose: (dataset: string) => void }) {
  const t = useT();
  const counts = useMemo(() => {
    const n = new Map<string, number>();
    for (const r of rows) n.set(r.dataset, (n.get(r.dataset) ?? 0) + 1);
    return [...n].sort((a, b) => b[1] - a[1]);
  }, [rows]);
  if (counts.length < 2) return null;
  return (
    <ul aria-label={t("cmp.dataset")} className="m-0 grid list-none grid-cols-[repeat(auto-fit,minmax(9.5rem,1fr))] gap-3 p-0 max-sm:grid-cols-2">
      {counts.map(([name, n]) => (
        <li key={name} className="flex min-w-0">
          <button
            type="button"
            aria-pressed={name === chosen}
            onClick={() => name !== chosen && onChoose(name)}
            className={cn("panel flex min-w-0 flex-1 cursor-pointer items-stretch overflow-hidden text-left outline-offset-[-2px] hover:bg-surface-2", name === chosen && "outline-2 outline-ink")}
          >
            <span aria-hidden className="flex w-10 shrink-0 bg-surface-2">
              <DatasetPicture dataset={name} />
            </span>
            <span className="min-w-0 px-2.5 py-2">
              <span className="block truncate text-ui font-medium" title={name}>
                {datasetName(name)}
              </span>
              <span className="tnum block text-xs text-ink-2">{t(n === 1 ? "cmp.dataset.one" : "cmp.dataset.many", { n })}</span>
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}
