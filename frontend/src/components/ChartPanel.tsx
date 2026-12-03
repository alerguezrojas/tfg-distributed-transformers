import { useState, type ReactNode } from "react";
import { Panel, Segmented } from "./ui/primitives";

export interface TableData {
  header: string[];
  rows: string[][];
}

/** The values of a chart as a table (the accessible twin of the drawing). */
export function ValueTable({ data, caption }: { data: TableData; caption: string }) {
  return (
    <div className="max-h-80 overflow-auto">
      <table className="w-full border-separate border-spacing-0 text-ui">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            {data.header.map((h, i) => (
              <th
                key={h}
                scope="col"
                className={`sticky top-0 h-8 border-b border-rule bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2 ${i === 0 ? "text-left" : "text-right"}`}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.rows.map((r) => (
            <tr key={r[0]} className="hover:bg-surface-2">
              {r.map((c, i) => (
                <td
                  key={i}
                  className={`h-8 border-b border-rule px-3 font-mono text-xs ${i === 0 ? "text-left" : "text-right"}`}
                >
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const VIEWS = [
  { value: "chart", label: "Chart" },
  { value: "table", label: "Table" },
] as const;

/** A panel with a title and, when the values are given, a Chart / Table switch. */
export function ChartPanel({
  title,
  table,
  children,
}: {
  title: string;
  table?: TableData;
  children: ReactNode;
}) {
  const [view, setView] = useState<"chart" | "table">("chart");
  return (
    <Panel>
      <div className="flex items-center justify-between gap-3 border-b border-rule px-4 py-2.5">
        <h3 className="text-ui font-medium">{title}</h3>
        {table && <Segmented label={`${title} view`} options={VIEWS} value={view} onChange={setView} />}
      </div>
      <div className="px-4 py-3">{table && view === "table" ? <ValueTable data={table} caption={title} /> : children}</div>
    </Panel>
  );
}
