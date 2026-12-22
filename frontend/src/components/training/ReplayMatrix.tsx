import { useCallback, useMemo, useRef, useState, type PointerEvent } from "react";
import { useT } from "../../i18n";
import type { ReplaySamples } from "../../lib/api";
import { classTag } from "../../lib/cases";
import { countsAt, fullestCell, packing, slotsByEpoch, storedIndex, travel, type ReplayClock } from "../../lib/replay";
import { useEpochIndex, useFrame, useSize } from "../../lib/replayHooks";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";

/** Room for the count at the top of a cell, and the air around its samples. */
const HEAD = 20;
const PAD = 6;

/** The confusion matrix of the monitored samples with every sample drawn in it: when the model
 * changes its answer the sample travels along its row to the new column. */
export function ReplayMatrix({
  clock, samples, epochs, picked, onPick,
}: { clock: ReplayClock; samples: ReplaySamples; epochs: number[]; picked: number; onPick: (i: number) => void }) {
  const t = useT();
  const { dark } = useTheme();
  const { labels, preds, classes } = samples;
  const n = classes.length;
  const index = useEpochIndex(clock);
  const stored = storedIndex(samples.epochs, epochs[index] ?? 0);
  const counts = useMemo(() => countsAt(samples, stored), [samples, stored]);
  const slots = useMemo(() => slotsByEpoch(preds, labels, n), [preds, labels, n]);
  const fullest = useMemo(() => fullestCell(preds, labels, n), [preds, labels, n]);
  const [area, { w, h }] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const places = useRef<Float32Array>(new Float32Array(0));
  const [over, setOver] = useState<number | null>(null);

  const cw = w / n;
  const ch = h / n;
  const { pitch, cols } = useMemo(() => packing(fullest, cw - 2 * PAD, ch - HEAD - PAD), [fullest, cw, ch]);

  const draw = useCallback(() => {
    const el = canvas.current;
    const ctx = el?.getContext("2d");
    if (!el || !ctx || w <= 0 || h <= 0) return;
    const ratio = window.devicePixelRatio || 1;
    if (el.width !== Math.round(w * ratio) || el.height !== Math.round(h * ratio)) {
      el.width = Math.round(w * ratio);
      el.height = Math.round(h * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const i = Math.floor(clock.pos);
    const a = storedIndex(samples.epochs, epochs[i] ?? 0);
    if (a < 0) return;
    const b = Math.max(a, storedIndex(samples.epochs, epochs[Math.min(i + 1, epochs.length - 1)] ?? 0));
    const u = travel(clock.pos - i);
    const css = getComputedStyle(el);
    const right = css.getPropertyValue("--accent");
    const wrong = css.getPropertyValue("--serious");
    const side = Math.max(1, pitch - (pitch > 4 ? 1.5 : 0.75));
    const at = (k: number, s: number) => {
      const slot = slots[k]?.[s] ?? 0;
      return {
        x: (preds[k]?.[s] ?? 0) * cw + PAD + (slot % cols) * pitch,
        y: (labels[s] ?? 0) * ch + HEAD + Math.floor(slot / cols) * pitch,
      };
    };
    if (places.current.length !== labels.length * 2) places.current = new Float32Array(labels.length * 2);
    const movers: number[] = [];
    const paint = (s: number) => {
      const p = at(a, s);
      const q = b === a ? p : at(b, s);
      const x = p.x + (q.x - p.x) * u;
      const y = p.y + (q.y - p.y) * u;
      places.current[2 * s] = x;
      places.current[2 * s + 1] = y;
      ctx.fillStyle = preds[u > 0.5 ? b : a]?.[s] === labels[s] ? right : wrong;
      ctx.fillRect(x, y, side, side);
    };
    labels.forEach((_, s) => {
      if (b !== a && preds[a]?.[s] !== preds[b]?.[s]) movers.push(s);
      else paint(s);
    });
    movers.forEach(paint);
    const ring = (s: number, width: number) => {
      ctx.strokeStyle = css.getPropertyValue("--ink");
      ctx.lineWidth = width;
      const gap = 2;
      ctx.strokeRect((places.current[2 * s] ?? 0) - gap, (places.current[2 * s + 1] ?? 0) - gap, side + 2 * gap, side + 2 * gap);
    };
    ring(picked, 2);
    if (over != null && over !== picked) ring(over, 1);
    // ``dark``: the colours are read again when the theme changes.
  }, [clock, samples, epochs, slots, preds, labels, cw, ch, w, h, pitch, cols, picked, over, dark]); // eslint-disable-line react-hooks/exhaustive-deps
  useFrame(clock, draw);

  const nearest = (e: PointerEvent<HTMLDivElement>): number | null => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left - pitch / 2;
    const y = e.clientY - r.top - pitch / 2;
    let best: number | null = null;
    let d2 = Math.max(10, pitch) ** 2;
    for (let s = 0; s < labels.length; s++) {
      const d = ((places.current[2 * s] ?? 0) - x) ** 2 + ((places.current[2 * s + 1] ?? 0) - y) ** 2;
      if (d < d2) {
        d2 = d;
        best = s;
      }
    }
    return best;
  };

  const rowH = n <= 6 ? 78 : n <= 9 ? 62 : 52;
  return (
    <div className="min-w-0">
      <div className="grid grid-cols-[4.5rem_minmax(0,1fr)] gap-x-3 sm:grid-cols-[6rem_minmax(0,1fr)]">
        <span />
        <div className="pb-1 text-xs text-ink-2">{t("replay.answer")}</div>
        <span className="self-end pb-1.5 text-xs text-ink-2">{t("replay.truth")}</span>
        <div className="grid" style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}>
          {classes.map((c, j) => (
            <span key={c} title={c} className="truncate border-b border-ink pb-1.5 pl-1.5 text-ui font-medium">
              <span className="sm:hidden">{classTag(classes, j)}</span>
              <span className="hidden sm:inline">{c}</span>
            </span>
          ))}
        </div>
        <div>
          {classes.map((c) => (
            <div key={c} title={c} className="flex items-start border-b border-rule pt-1 text-ui leading-4 [overflow-wrap:anywhere]" style={{ height: rowH }}>
              <span className="line-clamp-2">{c}</span>
            </div>
          ))}
        </div>
        <div
          ref={area}
          role="img"
          aria-label={t("replay.matrixLabel", { n: labels.length })}
          className={cn("relative", over != null && "cursor-pointer")}
          onPointerMove={(e) => setOver(nearest(e))}
          onPointerLeave={() => setOver(null)}
          onPointerDown={(e) => {
            const s = nearest(e);
            if (s != null) onPick(s);
          }}
        >
          <div aria-hidden className="grid" style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}>
            {counts.flatMap((row, i) =>
              row.map((c, j) => (
                <span
                  key={`${i}-${j}`}
                  className={cn(
                    "border-b border-l border-rule pt-0.5 pl-1.5 text-xs first:border-l-0",
                    i === j ? "bg-accent-soft font-semibold text-ink" : "text-ink-2",
                  )}
                  style={{ height: rowH }}
                >
                  {c > 0 ? c : ""}
                </span>
              )),
            )}
          </div>
          <canvas ref={canvas} aria-hidden className="pointer-events-none absolute inset-0 size-full" />
        </div>
      </div>
    </div>
  );
}
