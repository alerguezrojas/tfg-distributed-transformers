import type { ReactNode } from "react";

/** Cards of the same width as in the project's own lists. */
export function CardGrid({ label, children }: { label: string; children: ReactNode }) {
  return (
    <ul aria-label={label} className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(min(100%,19rem),1fr))] gap-4 p-0">
      {children}
    </ul>
  );
}

/** Name and value pairs at the bottom of a card, so that they line up across a row of cards. */
export function Facts({ rows }: { rows: readonly (readonly [string, ReactNode])[] }) {
  return (
    <dl className="m-0 mt-auto border-b border-rule text-ui">
      {rows.map(([name, value]) => (
        <div key={name} className="flex justify-between gap-4 border-t border-rule py-1.5">
          <dt className="shrink-0 text-ink-2">{name}</dt>
          <dd className="tnum m-0 min-w-0 text-right [overflow-wrap:anywhere]">{value}</dd>
        </div>
      ))}
    </dl>
  );
}
