import { Download } from "lucide-react";
import type { EChartsCoreOption } from "echarts/core";
import type { ReactNode } from "react";
import { downloadCsv } from "../../lib/compare";
import type { LegendItem } from "../../lib/compareCharts";
import { useT } from "../../i18n";
import { EChart } from "../EChart";
import { ValueTable, type TableData } from "../ValueTable";
import { Button, Panel } from "../ui/primitives";

/** The small button that saves a table as CSV (the browser builds the file; nothing is sent). */
export function DownloadCsvButton({ filename, data, label }: { filename: string; data: TableData; label?: string }) {
  const t = useT();
  return (
    <Button type="button" className="h-8 px-3 text-xs" onClick={() => downloadCsv(filename, data.header, data.rows)}>
      <Download aria-hidden size={13} strokeWidth={1.6} />
      {label ?? t("cmp.downloadCsv")}
    </Button>
  );
}

/** Names and colours of the series of a chart, as text (a drawn legend would wrap and cover
 * the plot with a dozen long names). */
export function Legend({ items }: { items: LegendItem[] }) {
  const t = useT();
  return (
    <ul className="m-0 flex list-none flex-wrap gap-x-5 gap-y-1 p-0 text-ui" aria-label={t("cmp.legend")}>
      {items.map((it) => (
        <li key={it.name} className="m-0 flex items-center gap-2">
          <span aria-hidden className="inline-block h-[3px] w-4 shrink-0 rounded-full" style={{ background: it.color }} />
          <span>{it.name}</span>
        </li>
      ))}
    </ul>
  );
}

interface Props {
  /** Heading above the chart; ``label`` is its accessible description. */
  title?: string;
  label: string;
  option: EChartsCoreOption;
  height: number;
  /** The values behind the drawing: the table twin and the CSV. */
  table: TableData;
  csvName: string;
  legend?: LegendItem[];
  /** Start with the table open (when it is the main way to read the values). */
  tableOpen?: boolean;
  highlight?: (row: number, col: number) => boolean;
  /** A line under the chart. */
  note?: ReactNode;
}

/** A chart in a panel with its legend, its table alternative and a CSV download. */
export function ChartPanel({ title, label, option, height, table, csvName, legend, note, tableOpen, highlight }: Props) {
  const t = useT();
  return (
    <Panel className="flex min-w-0 flex-col gap-3 px-4 pt-4 pb-3 sm:px-6">
      {title && <h3 className="m-0 text-base font-semibold">{title}</h3>}
      {legend && legend.length > 0 && <Legend items={legend} />}
      <EChart option={option} height={height} label={label} />
      {note && <p className="m-0 text-ui text-ink-2">{note}</p>}
      <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1">
        <details open={tableOpen} className="min-w-0 flex-1 text-ui text-ink-2">
          <summary className="w-fit cursor-pointer py-1 hover:text-ink">{t("cmp.showTable")}</summary>
          <div className="pt-2">
            <ValueTable data={table} caption={label} highlight={highlight} />
          </div>
        </details>
        <DownloadCsvButton filename={csvName} data={table} />
      </div>
    </Panel>
  );
}
