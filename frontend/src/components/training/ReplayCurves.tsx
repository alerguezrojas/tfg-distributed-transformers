import { useCallback, useId, useMemo, useRef, type PointerEvent } from "react";
import { useT } from "../../i18n";
import type { RunDetail } from "../../lib/api";
import { limits, linePath, type ReplayClock } from "../../lib/replay";
import { useEpochIndex, useFrame } from "../../lib/replayHooks";

const W = 1000;

interface Series {
  label: string;
  values: (number | null | undefined)[];
  color: string;
}

/** The curves being drawn as the run advances: the part already trained in full, the rest faint.
 * Two plots over the same epochs, each with its own scale, and the values of the epoch beside
 * them. Pressing on a plot moves the clock there. */
export function ReplayCurves({ detail, clock }: { detail: RunDetail; clock: ReplayClock }) {
  const t = useT();
  const { curves, metric_name: metric } = detail;
  const main: Series[] = useMemo(
    () => [{ label: t("kpi.validation", { metric }), values: curves.map((c) => c.val_metric), color: "var(--accent)" }],
    [curves, metric, t],
  );
  const loss: Series[] = useMemo(
    () => [
      { label: t("chart.valLoss"), values: curves.map((c) => c.val_loss), color: "var(--val-loss)" },
      { label: t("chart.trainLoss"), values: curves.map((c) => c.train_loss), color: "var(--train)" },
    ],
    [curves, t],
  );
  return (
    <div className="flex flex-col">
      <Plot n={curves.length} series={main} height={168} clock={clock} label={t("replay.curveMetric", { metric })} />
      <Plot n={curves.length} series={loss} height={112} clock={clock} label={t("replay.curveLoss")} />
      <EpochAxis epochs={curves.map((c) => c.epoch)} />
    </div>
  );
}

const ROW = "grid grid-cols-[minmax(0,1fr)] sm:grid-cols-[13rem_minmax(0,1fr)] sm:gap-x-10";

/** ``n`` comes from the curves and not from the clock, which learns of a new epoch of a live run
 * only after this has been drawn. */
function Plot({ n, series, height, clock, label }: { n: number; series: Series[]; height: number; clock: ReplayClock; label: string }) {
  const index = useEpochIndex(clock);
  const clip = useId();
  const past = useRef<SVGRectElement>(null);
  const cursor = useRef<HTMLDivElement>(null);
  const range = limits(series.map((s) => s.values));

  const draw = useCallback(() => {
    const share = n > 1 ? clock.pos / (n - 1) : 0;
    past.current?.setAttribute("width", String(share * W));
    if (cursor.current) cursor.current.style.left = `${share * 100}%`;
  }, [clock, n]);
  useFrame(clock, draw);

  if (!range) return null;
  const go = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    if (r.width <= 0) return;
    clock.pause();
    clock.seek(Math.round(((e.clientX - r.left) / r.width) * (n - 1)));
  };
  return (
    <div className={ROW}>
      <dl className="m-0 flex flex-wrap gap-x-6 gap-y-1 border-t border-rule py-2 sm:flex-col">
        {series.map((s, i) => (
          <div key={s.label}>
            <dt className="flex items-center gap-2 text-ui text-ink-2">
              <span aria-hidden className="h-[3px] w-4 shrink-0" style={{ background: s.color }} />
              {s.label}
            </dt>
            <dd className={i === 0 ? "m-0 text-2xl font-semibold" : "m-0 text-base font-semibold"}>{fmt(s.values[index])}</dd>
          </div>
        ))}
      </dl>
      <div
        role="img"
        aria-label={label}
        className="relative cursor-pointer touch-pan-y border-t border-rule select-none"
        style={{ height }}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture?.(e.pointerId);
          go(e);
        }}
        onPointerMove={(e) => {
          if (e.buttons === 1) go(e);
        }}
      >
        {/* The ends of the scale, outside the plot where there is a margin for them. */}
        <div aria-hidden className="pointer-events-none absolute inset-y-0 right-full mr-1.5 hidden flex-col justify-between py-0.5 text-right text-xs text-ink-2 sm:flex">
          <span>{range[1].toFixed(2)}</span>
          <span>{range[0].toFixed(2)}</span>
        </div>
        <svg aria-hidden viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="absolute inset-0 size-full overflow-visible">
          <defs>
            <clipPath id={clip}>
              <rect ref={past} x={0} y={-10} width={0} height={height + 20} />
            </clipPath>
          </defs>
          {[...series].reverse().map((s) => {
            const d = linePath(s.values, range, W, height);
            return (
              <g key={s.label} fill="none" stroke={s.color} strokeLinejoin="round">
                <path d={d} strokeWidth={1} opacity={0.3} vectorEffect="non-scaling-stroke" />
                <path d={d} strokeWidth={2.25} clipPath={`url(#${clip})`} vectorEffect="non-scaling-stroke" />
              </g>
            );
          })}
        </svg>
        <div ref={cursor} aria-hidden className="pointer-events-none absolute inset-y-0 w-px bg-ink" />
      </div>
    </div>
  );
}

/** The epochs under the plots: about ten labels at most, the first and the last always there. */
function EpochAxis({ epochs }: { epochs: number[] }) {
  const t = useT();
  const last = epochs.length - 1;
  const step = Math.max(1, Math.ceil(epochs.length / 10));
  const shown = epochs.map((_, i) => i).filter((i) => i === last || (i % step === 0 && last - i >= step * 0.6));
  return (
    <div className={ROW}>
      <span className="hidden border-t border-ink pt-1 text-xs text-ink-2 sm:block">{t("chart.epoch")}</span>
      <div aria-hidden className="relative h-6 border-t border-ink text-xs text-ink-2">
        {shown.map((i) => (
          <span
            key={i}
            className="absolute top-1"
            style={{ left: `${last > 0 ? (i / last) * 100 : 0}%`, transform: i === 0 ? undefined : `translateX(${i === last ? "-100%" : "-50%"})` }}
          >
            {epochs[i]}
          </span>
        ))}
      </div>
    </div>
  );
}

const fmt = (v: number | null | undefined) => (v == null ? "-" : v.toFixed(3));
