import type { ReactNode } from "react";
import { cn } from "../../lib/utils";

/** A titled part of the panel beside a 3D view. */
export function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-2">
      <h3 className="m-0 text-ui font-semibold">{title}</h3>
      {children}
    </section>
  );
}

/** A line of values over the snapshots, with the current one marked. Gaps where there is no value. */
export function Curve({ values, now, max, min = 0, className }: { values: (number | null)[]; now: number; max: number; min?: number; className?: string }) {
  const n = Math.max(1, values.length - 1);
  const y = (v: number) => 100 - (100 * (v - min)) / (max - min || 1);
  const d = values.map((v, i) => (v === null ? "" : `${i > 0 && values[i - 1] != null ? "L" : "M"}${(1000 * i) / n} ${y(v).toFixed(2)}`)).join("");
  const v = values[now];
  return (
    <span aria-hidden className={cn("relative block", className)}>
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" className="block h-full w-full overflow-visible">
        {min < 0 && <line x1="0" x2="1000" y1={y(0)} y2={y(0)} stroke="var(--rule-strong)" strokeWidth="1" vectorEffect="non-scaling-stroke" />}
        <path d={d} fill="none" stroke="var(--ink-2)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
      </svg>
      {v != null && <span className="absolute size-2 -translate-1/2 rounded-full bg-ink" style={{ left: `${(100 * now) / n}%`, top: `${y(v)}%` }} />}
    </span>
  );
}
