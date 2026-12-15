import { useState } from "react";
import { useT } from "../../i18n";
import type { ModelView } from "../../lib/api";
import { columns, depthOf, seenShare } from "../../lib/models";
import { Plate } from "../ui/primitives";
import { Silhouette, SilhouetteKey } from "./Silhouette";

const SIDE = 280;

/** The network block by block and, beside it, how much of the image has reached the centre of the
 * grid after the chosen block: measured on the real network with the gradient of that position. */
export function SeenFigure({ view }: { view: ModelView }) {
  const t = useT();
  const depth = depthOf(view.stages);
  const [picked, setPicked] = useState(1);
  const block = Math.min(picked, depth);
  const cols = columns(view.stages);
  const here = cols.find((c) => c.block === block);
  const stage = view.stages[here?.stage ?? 0];
  const box = view.seen[block - 1] ?? [0, 0, 0, 0];
  const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = box;
  const size = view.img_size;
  const grid = stage?.grid ?? 1;
  const cell = size / grid;
  const centre = Math.floor(grid / 2) * cell;
  const share = Math.round(seenShare(box, size) * 100);
  // Bars wide enough to point at, and the whole network in one line.
  const step = Math.max(9, Math.min(44, Math.floor(620 / cols.length)));
  const before = cols.findIndex((c) => c.block === 1);
  const whole = stage?.key === "class";
  return (
    <div className="grid gap-x-10 gap-y-6 xl:grid-cols-[minmax(0,1fr)_280px]">
      <Plate className="flex flex-col gap-3">
        <div className="overflow-x-auto pb-1">
          <Silhouette stages={view.stages} step={step} half={92} selected={block} onPick={setPicked} />
          {/* The slider runs under the columns of the blocks: not under the stem or the final projection. */}
          <input
            type="range"
            min={1}
            max={depth}
            value={block}
            onChange={(e) => setPicked(Number(e.target.value))}
            aria-label={t("md.seen.slider")}
            aria-valuetext={t("md.seen.block", { n: block, total: depth })}
            className="mt-2 block accent-ink"
            style={{ width: depth * step, marginLeft: before * step }}
          />
        </div>
        <div aria-live="polite">
          <p className="m-0 font-semibold">
            {t("md.seen.block", { n: block, total: depth })}
            {stage && stage.key !== "blocks" && <span className="font-normal text-ink-2">, {stage.name.toLowerCase()}</span>}
          </p>
          {stage && (
            <p className="m-0 mt-0.5 text-ui text-ink-2">
              {stage.mixing}. {t("md.seen.shape", { g: stage.grid, c: stage.channels })}
            </p>
          )}
        </div>
        <SilhouetteKey />
      </Plate>
      <figure className="m-0 flex min-w-0 flex-col gap-3 border-t border-rule-strong pt-3">
        <svg
          role="img"
          aria-label={t("md.seen.aria", { w: x1 - x0, h: y1 - y0, size, p: share })}
          viewBox={`0 0 ${size} ${size}`}
          className="block w-full max-w-[280px]"
          width={SIDE}
          height={SIDE}
        >
          <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="var(--accent)" opacity={0.22} />
          <Grid size={size} grid={grid} />
          <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke="var(--accent)" strokeWidth={size / 140} />
          {!whole && <rect x={centre} y={centre} width={cell} height={cell} fill="var(--ink)" />}
          <rect x={0} y={0} width={size} height={size} fill="none" stroke="var(--rule-strong)" strokeWidth={size / 140} />
        </svg>
        <figcaption className="text-ui text-ink-2">
          {whole
            ? t("md.seen.class")
            : share >= 100
              ? t("md.seen.all", { size })
              : t("md.seen.part", { w: x1 - x0, h: y1 - y0, size, p: share < 1 ? "<1" : share })}
        </figcaption>
        {view.summary && <p className="m-0 text-xs leading-[18px] text-ink-2">{view.summary}</p>}
      </figure>
    </div>
  );
}

/** The positions of the stage over the image: finer than 28 per side only its outline helps. */
function Grid({ size, grid }: { size: number; grid: number }) {
  const step = size / grid;
  const d = Array.from({ length: grid - 1 }, (_, i) => {
    const p = ((i + 1) * step).toFixed(2);
    return `M${p} 0V${size}M0 ${p}H${size}`;
  }).join("");
  return <path d={d} stroke="var(--rule-strong)" strokeWidth={size / 560} opacity={grid > 28 ? 0.45 : 0.9} fill="none" />;
}
