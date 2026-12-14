import { useState } from "react";
import { visibleRows, isFolded } from "../lib/rows";
import { ShowAllButton } from "./ui/primitives";

export interface TableData {
  header: string[];
  rows: string[][];
}

const FOLD_AT = 10;

/** The values of a chart as a table (the accessible twin of the drawing). ``highlight`` marks a
 * cell (row, column) in bold, e.g. the best value of a row. */
export function ValueTable({
  data,
  caption,
  highlight,
}: {
  data: TableData;
  caption: string;
  highlight?: (row: number, col: number) => boolean;
}) {
  const [all, setAll] = useState(false);
  const rows = visibleRows(data.rows, all, FOLD_AT);
  // No box with its own vertical scroll: a long table shows its first rows and a button for the rest.
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate border-spacing-0 text-ui">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            {data.header.map((h, i) => (
              <th
                key={h}
                scope="col"
                className={`sticky top-[var(--sticky-top)] h-8 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2 ${i === 0 ? "text-left" : "text-right"}`}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, ri) => (
            <tr key={ri} className="hover:bg-surface-2">
              {r.map((c, i) => (
                <td
                  key={i}
                  className={`h-8 border-b border-rule-soft px-3 text-ui ${i === 0 ? "text-left" : "text-right"} ${highlight?.(ri, i) ? "font-semibold text-accent" : ""}`}
                >
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {isFolded(data.rows.length, FOLD_AT) && <ShowAllButton expanded={all} total={data.rows.length} onToggle={() => setAll(!all)} />}
    </div>
  );
}
