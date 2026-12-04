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
                className={`sticky top-0 h-8 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2 ${i === 0 ? "text-left" : "text-right"}`}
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
                  className={`h-8 border-b border-rule-soft px-3 text-ui ${i === 0 ? "text-left" : "text-right"}`}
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
