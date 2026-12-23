import { linePoints } from "../../lib/runs";

const W = 92;
const H = 26;

/** How a run learned: its validation value epoch by epoch, on its own scale, and its best one (with a single
 * epoch, only that). The figures are in the columns beside it, so it is only drawn. */
export function Curve({ values }: { values: number[] }) {
  if (!values.length) return null;
  const points = linePoints(values, W, H, 4);
  const best = points[values.indexOf(Math.max(...values))]!;
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} aria-hidden className="block">
      <polyline points={points.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ")} fill="none" className="stroke-accent" strokeWidth={1.5} strokeLinejoin="round" />
      <circle cx={best[0]} cy={best[1]} r={2.5} className="fill-accent" />
    </svg>
  );
}
