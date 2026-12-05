import { useMemo, useState } from "react";
import { themeFor } from "../../lib/charts";
import { errorsApi, type DataChoice, type PerClassResult } from "../../lib/errorsApi";
import { f2, f3, fmtCount, perClassTable, sortClasses, trendTable, TREND_LABELS, weakestClasses, type ClassSort, type TrendMetric } from "../../lib/errors";
import { trendOption } from "../../lib/errorCharts";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { Panel, Segmented } from "../ui/primitives";
import { ClassChips, DataSwitch, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { TableDetails } from "./TableDetails";

const SORTS = [
  { value: "weakest", label: "Weakest first" },
  { value: "name", label: "By name" },
  { value: "support", label: "By size" },
] as const;

const METRICS = (Object.keys(TREND_LABELS) as TrendMetric[]).map((k) => ({ value: k, label: TREND_LABELS[k] }));

/** Per class: precision, recall and F1 of each class and how they moved over the epochs. */
export function PerClassView() {
  const { id, scope, ov } = useErrors();
  const data: DataChoice = scope.data ?? "full";
  const sc = { ...scope, data };
  const q = useErrorQuery(["per-class", sc.source, sc.epoch, data, sc.threshold ?? null], () => errorsApi.perClass(id, sc));
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <DataSwitch value={data} />
        {ov.task !== "multiclass" && q.data?.threshold != null && <ThresholdSlider value={q.data.threshold} />}
      </div>
      <Result q={q} what="the per-class scores">
        {(r) => <Body r={r} />}
      </Result>
    </div>
  );
}

function Bar({ value, tone }: { value: number | null | undefined; tone?: "accent" }) {
  return (
    <span className="flex items-center gap-2">
      <span className="h-1.5 w-16 shrink-0 rounded-[3px] bg-rule-soft" aria-hidden>
        <span className={cn("block h-1.5 rounded-[3px]", tone === "accent" ? "bg-accent" : "bg-ink-2")} style={{ width: `${(value ?? 0) * 100}%` }} />
      </span>
      <span className="tabular-nums">{f3(value)}</span>
    </span>
  );
}

function Body({ r }: { r: PerClassResult }) {
  const { scope } = useErrors();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const [sort, setSort] = useState<ClassSort>("weakest");
  const [metric, setMetric] = useState<TrendMetric>("f1");
  const [picked, setPicked] = useState<string[] | null>(null);
  const names = r.classes.map((c) => c.name);
  const chosen = picked ?? weakestClasses(r.classes, 4);
  const rows = useMemo(() => sortClasses(r.classes, sort), [r.classes, sort]);
  const trend = useMemo(() => trendOption(r, metric, chosen, theme, scope.epoch), [r, metric, chosen, theme, scope.epoch]);
  const where = r.threshold == null ? "the argmax of each sample" : `threshold ${f2(r.threshold)}`;
  const fromCsv = r.origin === "csv";
  const sorts = fromCsv ? SORTS.filter((s) => s.value !== "support") : SORTS;
  return (
    <>
      <ScopeNote>
        {fromCsv ? r.origin_note : `${r.note} Scores at ${where}.`}
        {!fromCsv && r.threshold_note && r.threshold != null ? ` ${r.threshold_note}` : ""}
      </ScopeNote>
      <Panel className="p-2 sm:p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 px-2 pb-3">
          <h3 className="m-0 text-base font-semibold">Precision, recall and F1 by class</h3>
          <Segmented label="Order of the classes" options={sorts} value={sort} onChange={setSort} />
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">Precision, recall and F1 of each class</caption>
            <thead>
              <tr>
                {["Class", "Samples", "Precision", "Recall", "F1"].map((h, k) => (
                  <th key={h} scope="col" className={cn("sticky top-0 h-9 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2", k < 1 ? "text-left" : k === 1 ? "text-right" : "text-left")}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((c) => (
                <tr key={c.name} className="hover:bg-surface-2">
                  <th scope="row" className="h-9 border-b border-rule-soft px-3 text-left font-normal [overflow-wrap:anywhere]">
                    {c.name}
                  </th>
                  <td className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">{fmtCount(c.support)}</td>
                  <td className="h-9 border-b border-rule-soft px-3">
                    <Bar value={c.precision} />
                  </td>
                  <td className="h-9 border-b border-rule-soft px-3">
                    <Bar value={c.recall} />
                  </td>
                  <td className="h-9 border-b border-rule-soft px-3">
                    <Bar value={c.f1} tone="accent" />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <HowToRead>
        Low recall means the model misses the class; low precision means it over-predicts it. {fromCsv ? "" : "The samples column says whether a weak score is on a rare class or a real failure."}
        {scope.source === "val" ? " The numbers are those of the epoch chosen above." : ""}
      </HowToRead>
      <TableDetails title="Per-class scores as a table" data={perClassTable(r)} />
      {r.trend.length > 0 ? (
        <section className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="m-0 text-base font-semibold">Trend across the inspected epochs</h3>
            <Segmented label="Metric of the trend" options={METRICS} value={metric} onChange={setMetric} />
          </div>
          <ClassChips label="Classes in the trend" names={names} value={chosen} onChange={setPicked} max={8} />
          <ChartCard
            title={`${TREND_LABELS[metric]} by epoch`}
            note={`${chosen.length} classes, at ${r.threshold == null ? "the argmax" : scope.threshold != null ? `threshold ${f2(r.threshold)}` : "the threshold each epoch recorded"}. The dotted line is the epoch shown above.`}
            option={trend}
            label={`${TREND_LABELS[metric]} of the chosen classes by epoch`}
            table={trendTable(r, metric, chosen)}
          />
        </section>
      ) : (
        scope.source === "val" && <p className="m-0 text-ui text-ink-2">The trend needs at least two inspected epochs.</p>
      )}
    </>
  );
}
