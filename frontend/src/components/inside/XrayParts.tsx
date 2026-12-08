import { useEffect, useRef } from "react";
import { cn } from "../../lib/utils";
import { fmtStat, heatPixels, histPath, rampGradient, scaleEnds, type Grid } from "../../lib/xray";

/** A map of ``h x w`` cells drawn at one pixel per cell and enlarged by the browser without
 * smoothing, so each cell stays a visible square. It gives the cell colours of ``lib/xray.ts``;
 * ``label`` is its text alternative (what the map shows, in words). */
export function HeatCanvas({
  map, max, stops, label, alpha, floor, min, className,
}: { map: Grid; max: number; min?: number; stops: string[]; label: string; alpha?: number; floor?: number; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const h = map.length;
  const w = map[0]?.length ?? 0;
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !h || !w) return;
    canvas.width = w;
    canvas.height = h;
    ctx.putImageData(new ImageData(heatPixels(map, max, stops, alpha, floor, min), w, h), 0, 0);
  }, [map, max, min, stops, alpha, floor, h, w]);
  // An empty label marks a map that is only decoration (its button already has a name).
  return (
    <canvas
      ref={ref}
      role={label ? "img" : undefined}
      aria-label={label || undefined}
      aria-hidden={label ? undefined : true}
      className={cn("block [image-rendering:pixelated]", className)}
    />
  );
}

/** The ramp as a bar with the two ends of its scale written under it. */
export function ScaleLegend({ stops, max, min = 0, text }: { stops: string[]; max: number; min?: number; text: (min: string, max: string) => string }) {
  const [lo, hi] = scaleEnds(max, min);
  return (
    <div className="flex flex-col gap-1">
      <div aria-hidden className="h-2 w-full max-w-72 rounded-full" style={{ background: rampGradient(stops) }} />
      <p className="m-0 text-xs text-slab-ink-2">{text(lo, hi)}</p>
    </div>
  );
}

/** Histogram of a module's output as a filled outline, with no axes (a row of the stack). */
export function MiniHistogram({ counts, color }: { counts: number[]; color: string }) {
  // Decoration: the module card gives the same histogram with its axes and a text alternative.
  return (
    <svg viewBox="0 0 72 20" preserveAspectRatio="none" aria-hidden className="block h-5 w-[72px] shrink-0">
      <path d={histPath(counts, 72, 20)} fill={color} fillOpacity={0.85} />
    </svg>
  );
}

/** The same histogram large, with its two axes: values between the module's minimum and maximum
 * on x, the count per bin (up to the tallest) on y. */
export function BigHistogram({
  counts, min, max, label, caption, color, axis,
}: { counts: number[]; min: number; max: number; label: string; caption: string; color: string; axis: string }) {
  const W = 320;
  const H = 120;
  const pad = { l: 8, b: 22 };
  const ticks = ([[0, "start"], [0.5, "middle"], [1, "end"]] as const).map(([f, anchor]) => ({
    x: pad.l + f * (W - pad.l), v: min + f * (max - min), anchor,
  }));
  return (
    <figure className="m-0 flex flex-col gap-1">
      <svg viewBox={`0 0 ${W} ${H + pad.b}`} role="img" aria-label={label} className="block h-auto w-full max-w-md">
        <g transform={`translate(${pad.l} 0)`}>
          <path d={histPath(counts, W - pad.l, H)} fill={color} fillOpacity={0.85} />
        </g>
        <line x1={pad.l} x2={W} y1={H} y2={H} stroke={axis} strokeWidth={1} />
        {ticks.map((tk) => (
          <g key={tk.x}>
            <line x1={tk.x} x2={tk.x} y1={H} y2={H + 4} stroke={axis} strokeWidth={1} />
            <text x={tk.x} y={H + 16} textAnchor={tk.anchor} fontSize={11} fill={axis}>
              {fmtStat(tk.v)}
            </text>
          </g>
        ))}
      </svg>
      <figcaption className="text-xs text-slab-ink-2">{caption}</figcaption>
    </figure>
  );
}
