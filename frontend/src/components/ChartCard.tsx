import type { EChartsCoreOption } from "echarts/core";
import { Download } from "lucide-react";
import type { ReactNode } from "react";
import { useT } from "../i18n";
import { saveText, slug, toCsv } from "../lib/download";
import { EChart } from "./EChart";
import { ValueTable, type TableData } from "./ValueTable";
import { Button, Plate } from "./ui/primitives";

interface Props {
  title: string;
  /** Short line under the title ("best epoch 3"). */
  note?: ReactNode;
  option: EChartsCoreOption;
  /** Accessible name of the drawing. */
  label: string;
  /** The values behind the chart: its table twin and the CSV of the download button. */
  table: TableData;
  height?: number;
  /** Between the title and the drawing (a summary bar, for example). */
  header?: ReactNode;
  children?: ReactNode;
}

/** A chart on its surface with the two alternatives to the drawing: the values as a table and a
 * small button that saves them as CSV (the file is built in the browser). */
export function ChartCard({ title, note, option, label, table, height = 280, header, children }: Props) {
  const t = useT();
  return (
    <Plate className="flex flex-col pb-2">
      <div className="flex items-start justify-between gap-x-4">
        <div className="min-w-0">
          <h3 className="m-0 text-base font-semibold">{title}</h3>
          {note && <p className="m-0 text-ui text-ink-2">{note}</p>}
        </div>
        <Button
          type="button"
          className="shrink-0 px-3 text-xs text-ink-2"
          onClick={() => saveText(`${slug(title)}.csv`, toCsv(table), "text/csv")}
          aria-label={t("chart.csv", { title })}
        >
          <Download aria-hidden size={14} strokeWidth={1.6} />
          CSV
        </Button>
      </div>
      {header}
      <div className="pt-3">
        <EChart option={option} height={height} label={label} />
      </div>
      {children}
      <details className="pt-1 pb-2 text-ui text-ink-2">
        <summary className="w-fit cursor-pointer py-1 hover:text-ink">{t("common.showTable")}</summary>
        <div className="pt-2">
          <ValueTable data={table} caption={label} />
        </div>
      </details>
    </Plate>
  );
}
