import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import {
  BLOCK_MAP_KEY,
  HOT_SHARE,
  SLAB_RAMP,
  blockStudy,
  cellShare,
  describeTravel,
  rampRgb,
  type BlockStudy,
} from "../../lib/blocks";

/** The dark block of the Overview: an isometric stack of the model's blocks lit by how far each
 * one's activation RMS travelled, next to the block x epoch heatmap of the same map. It renders
 * nothing while loading, on error, or when the model has no ``act_rms`` map (no blocks). */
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
    <section
      id="inside"
      aria-labelledby="inside-title"
      className="flex flex-wrap items-center gap-8 rounded-slab bg-slab p-6 text-slab-ink sm:p-8 lg:p-10"
    >
      <div className="min-w-0 flex-[1_1_340px]">
        <h2 id="inside-title" className="m-0 text-[clamp(21px,2.4vw,26px)] leading-[1.15] font-semibold tracking-[-0.025em]">
          {t("inblock.title")}
        </h2>
        <p className="mt-3.5 max-w-[440px] text-[17px] leading-7 text-slab-ink-2">{describeTravel(study)}</p>
        <Stack study={study} />
      </div>
      <figure className="m-0 min-w-0 flex-[999_1_520px]">
        <figcaption className="flex flex-wrap justify-between gap-x-3 gap-y-1 text-ui">
          <span className="font-semibold">{t("inblock.heat")}</span>
          <span className="text-slab-ink-2">{t("inblock.scaled")}</span>
        </figcaption>
        <Heat study={study} />
        <Link
          to={`/runs/${runId}/inside`}
          className="mt-6 inline-block rounded-full bg-slab-ink px-5 py-2.5 font-medium text-slab hover:bg-slab-ink hover:text-slab hover:no-underline hover:opacity-90"
        >
          {t("inblock.open")}
        </Link>
      </figure>
    </section>
  );
}

// Isometric slab: half-width, half-height and thickness of one block, and the viewBox width.
const HW = 170;
const HH = 64;
const THICK = 12;
const CX = 210;
const WIDTH = 520;
const PAD = 16;

const pts = (a: [number, number][]) => a.map((q) => q.join(",")).join(" ");

/** The stack: block 0 at the bottom, the last block on top. Each slab's colour follows the share
 * of the run's largest travel; the labels of the moving blocks are bold and white. */
function Stack({ study }: { study: BlockStudy }) {
  const tr = useT();
  const n = study.rows.length;
  // 36 px between slabs; more blocks squeeze the stack into the same height as 12 would take.
  const step = Math.min(36, (36 * 12) / n);
  const height = Math.round(2 * HH + (n - 1) * step + THICK + 2 * PAD);
  const everyNth = Math.max(1, Math.ceil(16 / step));
  const hotNames = study.rows.filter((r) => r.share > HOT_SHARE).map((r) => r.name);
  const aria = hotNames.length
    ? tr("inblock.stackHot", { n, names: hotNames.slice(-3).reverse().join(", ") })
    : tr("inblock.stack", { n });
  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${height}`}
      className="mt-3 block h-auto w-full max-w-[420px]"
      role="img"
      aria-label={aria}
    >
      {study.rows.map((r, i) => {
        const y = height - PAD - HH - THICK - i * step;
        const t = r.share;
        const hot = t > HOT_SHARE;
        const showLabel = hot || i % everyNth === 0;
        return (
          <g key={r.name}>
            <polygon points={pts([[CX - HW, y], [CX, y + HH], [CX, y + HH + THICK], [CX - HW, y + THICK]])} fill={rampRgb(SLAB_RAMP, 0.05 + t * 0.6)} />
            <polygon points={pts([[CX, y + HH], [CX + HW, y], [CX + HW, y + THICK], [CX, y + HH + THICK]])} fill={rampRgb(SLAB_RAMP, 0.02 + t * 0.5)} />
            <polygon
              points={pts([[CX, y - HH], [CX + HW, y], [CX, y + HH], [CX - HW, y]])}
              fill={rampRgb(SLAB_RAMP, 0.12 + t * 0.85)}
              stroke="var(--slab)"
              strokeWidth="1"
            />
            {showLabel && (
              <>
                <line x1={CX + HW + 6} y1={y + 4} x2={CX + HW + 40} y2={y + 4} stroke="#4a4560" strokeWidth="1" />
                <text x={CX + HW + 46} y={y + 8} fontSize="13" fill={hot ? "#ffffff" : "#8f8aa6"} fontWeight={hot ? 600 : 400}>
                  {r.name}
                </text>
              </>
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** Block x epoch heatmap, the first block on top. Wide runs scroll inside their box. */
function Heat({ study }: { study: BlockStudy }) {
  const t = useT();
  const { rows, epochs, max } = study;
  const first = epochs[0];
  const last = epochs[epochs.length - 1];
  return (
    <div className="mt-4 overflow-x-auto">
      <div
        role="img"
        aria-label={t("inblock.heatAria", { n: rows.length, first: first ?? "", last: last ?? "" })}
        className="grid min-w-[480px] grid-cols-[72px_minmax(0,1fr)] gap-2.5"
      >
        <div className="flex flex-col gap-[3px] text-right text-[13px] text-slab-ink-2">
          {[...rows].reverse().map((r) => (
            <div key={r.name} className="h-6 leading-6">
              {r.name}
            </div>
          ))}
        </div>
        <div className="flex flex-col gap-[3px]">
          {[...rows].reverse().map((r) => (
            <div key={r.name} className="grid gap-[3px]" style={{ gridTemplateColumns: `repeat(${epochs.length}, minmax(0, 1fr))` }}>
              {epochs.map((e, j) => {
                const v = r.values[j] ?? null;
                return (
                  <div
                    key={e}
                    className="h-6 rounded"
                    style={{ background: rampRgb(SLAB_RAMP, cellShare(v, max)) }}
                    title={v == null ? t("inblock.cellNone", { name: r.name, epoch: e }) : t("inblock.cell", { name: r.name, epoch: e, value: cellShare(v, max).toFixed(2) })}
                  />
                );
              })}
            </div>
          ))}
        </div>
      </div>
      <div className="flex min-w-[480px] justify-between pt-2.5 pl-[82px] text-[13px] text-slab-ink-2">
        <span>{t("inblock.epoch", { n: first ?? "" })}</span>
        <span>{t("inblock.epoch", { n: last ?? "" })}</span>
      </div>
    </div>
  );
}
