import type { CompareView } from "../../lib/api";
import { cellText, statusTone, visibleColumns } from "../../lib/compare";
import { useT } from "../../i18n";
import { cn } from "../../lib/utils";
import { Panel, Status, TD, TH } from "../ui/primitives";

/** Columns whose text is a name or a setting rather than a number: left-aligned. */
const TEXT_COLUMNS = new Set(["Run", "Status", "Started", "Env", "Dataset", "Seeds", "Model", "Strategy", "Precision", "Loss", "Providers", "Color jitter", "Train and val"]);

/** The final values of every series, one row each. The best value of every result column is in the
 * accent colour and bold; ``hide`` leaves out the columns every series shares. */
export function FinalTable({ view, names, hide }: { view: CompareView; names: string[]; hide: boolean }) {
  const t = useT();
  const cols = visibleColumns(view, hide);
  return (
    <Panel className="overflow-auto">
      <table className="w-full border-separate border-spacing-0 text-ui">
        <caption className="sr-only">{t("cmp.final.caption")}</caption>
        <thead>
          <tr>
            {cols.map((c, k) => {
              const { key, label } = view.table.columns[c]!;
              return (
                <th
                  key={key}
                  scope="col"
                  className={cn(TH, "h-10", k === 0 && "left-0 z-20 pl-6", TEXT_COLUMNS.has(key) ? "text-left" : "text-right")}
                >
                  {label || key}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {view.table.rows.map((_, r) => (
            <tr key={r} className="group hover:bg-surface-2">
              {cols.map((c, k) => {
                const col = view.table.columns[c]!;
                const text = cellText(view, names, r, c);
                const best = col.best.includes(r);
                return (
                  <td
                    key={col.key}
                    className={cn(
                      TD,
                      "h-11 align-middle whitespace-nowrap",
                      TEXT_COLUMNS.has(col.key) ? "text-left" : "tnum text-right",
                      k === 0 && "sticky left-0 z-10 max-w-72 truncate bg-surface pl-6 font-medium group-hover:bg-surface-2",
                      best && "font-semibold text-accent",
                    )}
                    title={k === 0 ? text : undefined}
                  >
                    {col.key === "Status" ? <Status tone={statusTone(text)}>{text}</Status> : text}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}
