import { linePoints } from "../../lib/runs";

const W = 92;

/** How a run learned: its validation value epoch by epoch, on its own scale, and its best one (with a single
 * epoch, only that). The figures are beside it, so it is only drawn. ``color`` is that of the run in the
 * charts of the page, if it has one; ``fill`` takes the width of its box, ``h`` pixels high. */
export function Curve({ values, color, fill = false, h: H = 26 }: { values: number[]; color?: string; fill?: boolean; h?: number }) {
  if (!values.length) return null;
  const points = linePoints(values, W, H, 4);
  const best = points[values.indexOf(Math.max(...values))]!;
  return (
    <svg width={fill ? "100%" : W} height={H} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio={fill ? "none" : undefined} aria-hidden className="block overflow-visible">
      <polyline points={points.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ")} fill="none" className={color ? undefined : "stroke-accent"} stroke={color} strokeWidth={1.5} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
      {/* A round-capped point keeps its shape when the drawing is stretched. */}
      <path d={`M${best[0]} ${best[1]}h0`} className={color ? undefined : "stroke-accent"} stroke={color} strokeWidth={5} strokeLinecap="round" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
