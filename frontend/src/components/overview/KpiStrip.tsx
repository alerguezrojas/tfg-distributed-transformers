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

/** The figures of a run in one rounded surface, separated by thin rules. */
export function KpiStrip({ items, label }: { items: Kpi[]; label: string }) {
  return (
    <section
      aria-label={label}
      // Under four figures the cells keep their quarter of the width instead of stretching.
      style={{ "--kpi-w": `${items.length * 25}%` } as CSSProperties}
      className={cn(
        "grid grid-cols-[repeat(auto-fit,minmax(min(100%,200px),1fr))] overflow-hidden rounded-surface bg-surface",
        items.length < 4 && "lg:max-w-[var(--kpi-w)]",
      )}
    >
      {items.map((k) => (
        <div key={k.label} className="px-6 py-6 shadow-[inset_-1px_0_0_var(--rule-soft)] sm:px-7">
          <div className="text-ui text-ink-2">{k.label}</div>
          <div className="mt-0.5 text-[clamp(30px,4vw,38px)] leading-[1.15] font-semibold tracking-[-0.025em] text-accent">{k.value}</div>
          {k.delta ? (
            <div className="text-[13px] text-ink-2">
              <span className={k.delta.good === false ? "font-semibold text-ink" : "font-semibold text-good"}>{k.delta.text}</span> {k.delta.reference}
            </div>
          ) : (
            k.note && <div className="text-[13px] text-ink-2">{k.note}</div>
          )}
        </div>
      ))}
    </section>
  );
}
