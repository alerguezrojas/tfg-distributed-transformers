import type { EChartsCoreOption } from "echarts/core";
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
  /** A click on a point that carries a name. */
  onPick?: (name: string) => void;
  children?: ReactNode;
}

/** A chart on its surface with the two alternatives to the drawing: the values as a table and a
 * small button that saves them as CSV (the file is built in the browser). */
export function ChartCard({ title, note, option, label, table, height = 280, header, onPick, children }: Props) {
  const t = useT();
  return (
    <Plate className="flex flex-col">
      <div className="flex items-start justify-between gap-x-4">
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-3">
          <h3 className="m-0 text-base font-semibold">{title}</h3>
          {note && <p className="m-0 text-ui text-ink-2">{note}</p>}
        </div>
        <Button
          type="button"
          title={t("chart.csv", { title })}
          className="-my-1 shrink-0 border-transparent bg-transparent px-1.5 text-xs text-ink-2"
          onClick={() => saveText(`${slug(title)}.csv`, toCsv(table), "text/csv")}
          aria-label={t("chart.csv", { title })}
        >
          CSV
        </Button>
      </div>
      {header}
      <div className="pt-3">
        <EChart option={option} height={height} label={label} onPick={onPick} />
      </div>
      {children}
      <details className="pt-1 text-xs text-ink-2">
        <summary className="w-fit cursor-pointer py-1 hover:text-ink">{t("common.showTable")}</summary>
        <div className="pt-2">
          <ValueTable data={table} caption={label} />
        </div>
      </details>
    </Plate>
  );
}
