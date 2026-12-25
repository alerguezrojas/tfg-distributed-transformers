import { useT } from "../../i18n";
import type { OutlineRun } from "../../lib/api";
import { attending, depth, outlineColumns } from "../../lib/families";
import { CHANNEL_SCALE, doublings, GRID_SCALE } from "../../lib/models";

const W = 260;
const HALF = 40;
const MOST = 86;             // columns that fit with their gap
const WIDEST = 12;

/** The outline of a network of timm: one column per block, its grid above the line and its channels below,
 * on the scales of the project's own silhouettes. Above the line, the blocks with attention are filled and
 * the ones without it are not. */
export function Outline({ outline }: { outline: OutlineRun[] }) {
  const t = useT();
  if (outline.length === 0) return <p className="m-0 flex h-[84px] items-end text-ui text-ink-2">{t("fam.noOutline")}</p>;
  const cols = outlineColumns(outline, MOST);
  const step = Math.min(W / cols.length, WIDEST);
  const gap = step > 5 ? 1.5 : 0.7;
  const grids = [...new Set(outline.map((r) => r.grid))];
  const channels = outline.map((r) => r.channels);
  const label = t("fam.outline", {
    n: depth(outline), a: attending(outline), from: grids[0]!, to: grids[grids.length - 1]!, least: Math.min(...channels), most: Math.max(...channels),
  });
  return (
    <svg role="img" aria-label={label} viewBox={`0 0 ${W} ${2 * HALF + 4}`} className="block h-auto w-full max-w-[300px]">
      {cols.map((r, i) => {
        const up = Math.max(doublings(r.grid, GRID_SCALE) * HALF, 1);
        const line = r.attention ? 0 : Math.min(1, (step - gap) / 3);
        return (
          <g key={i}>
            <rect
              x={i * step + line / 2} y={HALF + 1 - up + line / 2} width={step - gap - line} height={up - line}
              fill={r.attention ? "var(--accent)" : "transparent"} stroke={line ? "var(--accent)" : "none"} strokeWidth={line}
            />
            <rect x={i * step} y={HALF + 3} width={step - gap} height={Math.max(doublings(r.channels, CHANNEL_SCALE) * HALF, 1)} fill="var(--train)" />
          </g>
        );
      })}
    </svg>
  );
}

export function OutlineKey() {
  const t = useT();
  const box = "inline-block size-2.5";
  return (
    <p className="m-0 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-ink-2">
      <span className="inline-flex items-center gap-1.5">
        <span aria-hidden className={`${box} bg-accent`} />
        {t("fam.key.with")}
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span aria-hidden className={`${box} border border-accent`} />
        {t("fam.key.without")}
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span aria-hidden className={box} style={{ background: "var(--train)" }} />
        {t("md.sil.channels")}
      </span>
      <span>{t("fam.key.how")}</span>
    </p>
  );
}
