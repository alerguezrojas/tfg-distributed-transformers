import { cn } from "../../lib/utils";

export interface Kpi {
  label: string;
  value: string;
  /** A short line under the value ("epoch 14 of 15"). */
  note?: string;
  /** Change against a reference ("+0.132 since epoch 1 (0.696)"). */
  delta?: { text: string; reference: string; good?: boolean };
}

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

/** The figure of a card: large, with its change under it. */
export function Figure({ of: k }: { of: Kpi }) {
  return (
    <p className="m-0">
      <span className="tnum block text-3xl font-semibold tracking-[-0.022em]">{k.value}</span>
      <Change of={k} className="mt-1" />
    </p>
  );
}
