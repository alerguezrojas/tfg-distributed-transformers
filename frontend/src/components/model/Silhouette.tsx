import { useT } from "../../i18n";
import type { ModelStage } from "../../lib/api";
import { CHANNEL_SCALE, GRID_SCALE, columns, depthOf, doublings } from "../../lib/models";
import { cn } from "../../lib/utils";

interface Props {
  stages: ModelStage[];
  /** Width of a block's column and height of each half, in px of the drawing. */
  step: number;
  half: number;
  /** Number of the block to mark (from 1) and what to do when one is pointed at or picked. */
  selected?: number | null;
  onPick?: (block: number) => void;
  className?: string;
}

/** A network as its outline: one column per block, the grid it works on above the line and its
 * channels below, both on a scale where each step is a doubling. A ViT is a flat band; a network
 * that shrinks the grid goes down as a staircase while its channels grow. */
export function Silhouette({ stages, step, half, selected, onPick, className }: Props) {
  const t = useT();
  const cols = columns(stages);
  const W = cols.length * step;
  const gap = step > 6 ? 1.5 : 0.8;
  const bar = step - gap;
  const label = t("md.sil.aria", {
    n: depthOf(stages),
    grids: [...new Set(stages.map((s) => s.grid))].join(", "),
    channels: [...new Set(stages.map((s) => s.channels))].join(", "),
  });
  return (
    <svg role="img" aria-label={label} viewBox={`0 0 ${W} ${2 * half + 2}`} width={W} height={2 * half + 2} className={cn("block", className)}>
      {cols.map((c, i) => {
        const up = doublings(c.grid, GRID_SCALE) * half;
        const down = doublings(c.channels, CHANNEL_SCALE) * half;
        const on = selected != null && c.block === selected;
        const faded = c.block == null || (selected != null && !on);
        return (
          <g key={i} opacity={faded ? 0.45 : 1}>
            <rect x={i * step} y={half - up} width={bar} height={up} fill="var(--accent)" />
            <rect x={i * step} y={half + 2} width={bar} height={down} fill="var(--train)" />
            {onPick && c.block != null && (
              <rect
                x={i * step - gap / 2}
                y={0}
                width={step}
                height={2 * half + 2}
                fill="transparent"
                className="cursor-pointer"
                onPointerEnter={() => onPick(c.block ?? 1)}
                onClick={() => onPick(c.block ?? 1)}
              />
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** The key of the two halves of a silhouette. */
export function SilhouetteKey() {
  const t = useT();
  return (
    <p className="m-0 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-ink-2">
      <span className="inline-flex items-center gap-1.5">
        <span aria-hidden className="inline-block size-2.5 bg-accent" />
        {t("md.sil.grid")}
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span aria-hidden className="inline-block size-2.5" style={{ background: "var(--train)" }} />
        {t("md.sil.channels")}
      </span>
      <span>{t("md.sil.scale")}</span>
    </p>
  );
}
