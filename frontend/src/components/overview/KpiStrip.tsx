import type { CSSProperties, ReactNode } from "react";
import { cn } from "../../lib/utils";

export interface Kpi {
  label: string;
  value: string;
  /** A short line under the value ("epoch 14 of 15"). */
  note?: ReactNode;
  /** Change against a reference ("+0.132 since epoch 1 (0.696)"): in the good colour when the
   * figure improved (``good``, the default), in plain ink when it got worse. */
  delta?: { text: string; reference: string; good?: boolean };
}

/** The figures of a run, on the page: an ink rule on top of each and the value in ink. */
export function KpiStrip({ items, label }: { items: Kpi[]; label: string }) {
  return (
    <section
      aria-label={label}
      // Under four figures the cells keep their quarter of the width instead of stretching.
      style={{ "--kpi-w": `${items.length * 25}%` } as CSSProperties}
      className={cn(
        "grid grid-cols-[repeat(auto-fit,minmax(min(100%,170px),1fr))] gap-x-6 gap-y-5",
        items.length < 4 && "lg:max-w-[var(--kpi-w)]",
      )}
    >
      {items.map((k) => (
        <div key={k.label} className="border-t border-ink pt-2">
          <div className="text-ui text-ink-2">{k.label}</div>
          <div className="tnum mt-0.5 text-[26px] leading-8 font-medium tracking-[-0.01em] text-ink">{k.value}</div>
          {k.delta ? (
            <div className="text-xs leading-[18px] text-ink-2">
              <span className={k.delta.good === false ? "font-semibold text-ink" : "font-semibold text-good"}>{k.delta.text}</span> {k.delta.reference}
            </div>
          ) : (
            k.note && <div className="text-xs leading-[18px] text-ink-2">{k.note}</div>
          )}
        </div>
      ))}
    </section>
  );
}
