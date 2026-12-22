import { cn } from "../../lib/utils";
import type { Kpi } from "./KpiStrip";

/** The change of a figure and what it is measured against, or its note. */
export function Change({ of: k, className }: { of: Pick<Kpi, "delta" | "note">; className?: string }) {
  if (!k.delta && !k.note) return null;
  return (
    <span className={cn("block text-xs text-ink-2", className)}>
      {k.delta ? (
        <>
          <span className="font-medium text-ink">{k.delta.text}</span> {k.delta.reference}
        </>
      ) : (
        k.note
      )}
    </span>
  );
}

/** The figure of a card: large, with its change under it. ``at`` says which epoch it is of. */
export function Figure({ of: k, at }: { of: Kpi; at?: string }) {
  return (
    <p className="m-0">
      <span className="tnum block text-3xl font-semibold tracking-[-0.022em]">
        {k.value}
        {at && <span className="ml-2 text-xs font-normal tracking-normal text-ink-2">{at}</span>}
      </span>
      <Change of={k} className="mt-1" />
    </p>
  );
}
