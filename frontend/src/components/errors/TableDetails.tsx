import { Download } from "lucide-react";
import { useT } from "../../i18n";
import { saveText, slug, toCsv } from "../../lib/download";
import { ValueTable, type TableData } from "../ValueTable";
import { Button, Panel } from "../ui/primitives";

/** A table that comes with its own download: closed under a line, for the numbers behind a view
 * that is not a chart (a matrix, a list of classes). Same pattern as the table under a chart. */
export function TableDetails({ title, data, open }: { title: string; data: TableData; open?: boolean }) {
  const t = useT();
  return (
    <Panel className="px-4 py-2 sm:px-6">
      <details open={open} className="text-ui text-ink-2">
        <summary className="w-fit cursor-pointer py-2 hover:text-ink">{title}</summary>
        <div className="flex flex-col gap-2 pb-3">
          <Button type="button" className="h-8 w-fit px-3 text-xs text-ink-2" onClick={() => saveText(`${slug(title)}.csv`, toCsv(data), "text/csv")} aria-label={t("chart.csv", { title })}>
            <Download aria-hidden size={14} strokeWidth={1.6} />
            CSV
          </Button>
          <ValueTable data={data} caption={title} />
        </div>
      </details>
    </Panel>
  );
}
