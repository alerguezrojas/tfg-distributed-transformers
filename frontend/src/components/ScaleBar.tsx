import { useT } from "../i18n";
import type { HeatScale } from "../lib/charts";

/** Colour scale of a heatmap: a bar of its colours with ticks underneath. ECharts
 * paints the cells; this is the legend, so the ticks can be real values. */
export function ScaleBar({ scale, label }: { scale: HeatScale; label: string }) {
  const tr = useT();
  const gradient = `linear-gradient(to right, ${scale.colors.join(", ")})`;
  return (
    <figure aria-label={tr("inside.colourScale", { label })} className="m-0 flex flex-col gap-1 pb-6">
      <figcaption className="text-xs text-ink-2">{label}</figcaption>
      <div className="relative h-2.5 w-full max-w-72 rounded-full border border-rule-strong" style={{ background: gradient }}>
        {scale.ticks.map((t) => (
          <span key={t.label}>
            <span aria-hidden className="absolute top-full h-1 w-px bg-rule-strong" style={{ left: `${t.frac * 100}%` }} />
            <span
              className="absolute top-full mt-1.5 text-xs whitespace-nowrap text-ink-2"
              style={{
                left: `${t.frac * 100}%`,
                transform: `translateX(${t.frac <= 0.001 ? "0" : t.frac >= 0.999 ? "-100%" : "-50%"})`,
              }}
            >
              {t.label}
            </span>
          </span>
        ))}
      </div>
    </figure>
  );
}
