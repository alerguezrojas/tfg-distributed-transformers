import type { ReactNode } from "react";
import type { KpiSpec } from "../../lib/overview";
import { cn } from "../../lib/utils";

export interface Kpi {
  label: string;
  value: string;
  /** A short line under the value ("epoch 14 of 15"). */
  note?: ReactNode;
  /** Change against a reference ("+0.132 since epoch 1 (0.696)"): in the good colour when the
   * figure improved (``good``, the default), in plain ink when it got worse. */
  delta?: { text: string; reference: string; good?: boolean };
  from?: KpiSpec["from"];
}

/** The figures of a run in one band: cells parted by a hairline, all of the same height. */
export function KpiStrip({ items, label }: { items: Kpi[]; label: string }) {
  return (
    <section aria-label={label} className="overflow-hidden border-y border-rule">
      {/* Every cell has its line on the left and on top; the outer ones are cut by the band. */}
      <div className="-mt-px -ml-4 flex flex-wrap">
        {items.map((k) => (
          <div key={k.label} className="min-w-[150px] flex-1 border-t border-l border-rule-soft px-4 py-3">
            <div className="text-xs text-ink-2">{k.label}</div>
            <div className="tnum text-xl font-semibold text-ink">{k.value}</div>
            {k.delta ? (
              <div className="text-xs text-ink-2">
                <span className={cn("font-semibold", k.delta.good === false ? "text-ink" : "text-good")}>{k.delta.text}</span> {k.delta.reference}
              </div>
            ) : (
              k.note && <div className="text-xs text-ink-2">{k.note}</div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}
