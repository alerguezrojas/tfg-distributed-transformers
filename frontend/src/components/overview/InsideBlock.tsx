import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { BLOCK_MAP_KEY, HOT_SHARE, blockStudy, cellShare, describeTravel, type BlockStudy } from "../../lib/blocks";
import { fmtValue } from "../../lib/charts";
import { useLiveMs } from "../../lib/live";
import { cn } from "../../lib/utils";
import { Section } from "../ui/primitives";

/** "Inside the model" in the Overview: the block x epoch heatmap of the activation RMS and, beside
 * each block, how far it travelled during the run. It renders nothing while loading, on error, or
 * when the model has no ``act_rms`` map (no blocks). */
export function InsideBlock({ runId, hasLayers }: { runId: string; hasLayers: boolean }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({
    queryKey: ["layer-study", runId],
    queryFn: () => api.layerStudy(runId),
    refetchInterval: live,
    enabled: hasLayers,
  });
  const study = blockStudy(q.data?.maps.find((m) => m.key === BLOCK_MAP_KEY));
  if (!hasLayers || !study) return null;
  return (
    <Section
      id="inside"
      title={t("inblock.title")}
      description={describeTravel(study)}
      actions={<Link to={`/runs/${runId}/inside`} className="text-ui">{t("inblock.open")}</Link>}
    >
      <figure className="m-0 min-w-0">
        <Heat study={study} />
        <figcaption className="mt-3 text-ui text-ink-2">
          {t("inblock.heat")}. {t("inblock.scaled")}.
        </figcaption>
      </figure>
    </Section>
  );
}

const GRID = "grid items-center gap-x-3";
/** Numbered blocks need little room; the module names of other networks, more. */
const COLUMNS = { short: "grid-cols-[4.5rem_minmax(0,1fr)_6.5rem]", long: "grid-cols-[9rem_minmax(0,1fr)_9rem]" };

/** Block x epoch heatmap, the last block on top as in a drawing of the network, with the travel of
 * each block (highest minus lowest epoch) as a bar. Wide runs scroll inside their box. */
function Heat({ study }: { study: BlockStudy }) {
  const t = useT();
  const { rows, epochs, max } = study;
  const first = epochs[0];
  const last = epochs[epochs.length - 1];
  const shown = [...rows].reverse();
  const grid = cn(GRID, COLUMNS[rows.some((r) => r.name.length > 10) ? "long" : "short"]);
  return (
    <div className="overflow-x-auto">
      <div className="min-w-[440px]">
        <div
          role="img"
          aria-label={t("inblock.heatAria", { n: rows.length, first: first ?? "", last: last ?? "" })}
          className="flex flex-col gap-0.5"
        >
          {shown.map((r) => (
            <div key={r.name} className={grid}>
              <span title={r.name} className="truncate text-xs text-ink-2">{r.name}</span>
              <span className="grid gap-0.5" style={{ gridTemplateColumns: `repeat(${epochs.length}, minmax(0, 1fr))` }}>
                {epochs.map((e, j) => {
                  const v = r.values[j] ?? null;
                  return (
                    <span
                      key={e}
                      className="h-[18px] rounded-[3px]"
                      style={{ background: v == null ? "transparent" : `color-mix(in srgb, var(--accent) ${Math.round(100 * cellShare(v, max))}%, var(--surface-2))` }}
                      title={v == null ? t("inblock.cellNone", { name: r.name, epoch: e }) : t("inblock.cell", { name: r.name, epoch: e, value: cellShare(v, max).toFixed(2) })}
                    />
                  );
                })}
              </span>
              <span className="flex items-center gap-2" title={t("inblock.travelTip", { name: r.name, value: fmtValue(r.travel, 3) })}>
                <span className="relative h-1 min-w-0 flex-1">
                  <span className={cn("absolute inset-y-0 left-0 rounded-full", r.share > HOT_SHARE ? "bg-ink" : "bg-rule-strong")} style={{ width: `${Math.max(1, 100 * r.share)}%` }} />
                </span>
                <span className={cn("tnum w-11 text-right text-xs", r.share > HOT_SHARE ? "font-semibold" : "text-ink-2")}>{fmtValue(r.travel, 3)}</span>
              </span>
            </div>
          ))}
        </div>
        <div className={cn(grid, "pt-1.5 text-xs text-ink-2")}>
          <span />
          <span className="flex justify-between">
            <span>{t("inblock.epoch", { n: first ?? "" })}</span>
            <span>{t("inblock.epoch", { n: last ?? "" })}</span>
          </span>
          <span className="text-right">{t("inblock.travel")}</span>
        </div>
      </div>
    </div>
  );
}
