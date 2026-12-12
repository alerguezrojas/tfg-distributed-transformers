import { useMemo, useState } from "react";
import { themeFor } from "../../lib/charts";
import { errorsApi, type DataChoice, type PerClassResult } from "../../lib/errorsApi";
import { f2, f3, fmtCount, perClassTable, sortClasses, trendTable, TREND_LABELS, weakestClasses, type ClassSort, type TrendMetric } from "../../lib/errors";
import { trendOption } from "../../lib/errorCharts";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { Panel, Segmented } from "../ui/primitives";
import { ClassChips, DataSwitch, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { TableDetails } from "./TableDetails";

const SORTS = [
  { value: "weakest", label: "err.pc.weakest" },
  { value: "name", label: "err.pc.name" },
  { value: "support", label: "err.pc.size" },
] as const satisfies readonly { value: string; label: MessageKey }[];

/** Per class: precision, recall and F1 of each class and how they moved over the epochs. */
export function PerClassView() {
  const { id, scope, ov } = useErrors();
  const t = useT();
  const data: DataChoice = scope.data ?? "full";
  const sc = { ...scope, data };
  const q = useErrorQuery(["per-class", sc.source, sc.epoch, data, sc.threshold ?? null], () => errorsApi.perClass(id, sc));
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <DataSwitch value={data} />
        {ov.task !== "multiclass" && q.data?.threshold != null && <ThresholdSlider value={q.data.threshold} />}
      </div>
      <Result q={q} what={t("err.what.perClass")}>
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
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const [sort, setSort] = useState<ClassSort>("weakest");
  const [metric, setMetric] = useState<TrendMetric>("f1");
  const [picked, setPicked] = useState<string[] | null>(null);
  const names = r.classes.map((c) => c.name);
  const chosen = picked ?? weakestClasses(r.classes, 4);
  const rows = useMemo(() => sortClasses(r.classes, sort), [r.classes, sort]);
  const trend = useMemo(() => trendOption(r, metric, chosen, theme, scope.epoch), [r, metric, chosen, theme, scope.epoch]);
  const where = r.threshold == null ? t("err.pc.argmax") : t("err.pc.thr", { t: f2(r.threshold) });
  const METRICS = (Object.keys(TREND_LABELS) as TrendMetric[]).map((k) => ({ value: k, label: t(TREND_LABELS[k]) }));
  const fromCsv = r.origin === "csv";
  const sorts = (fromCsv ? SORTS.filter((s) => s.value !== "support") : SORTS).map((s) => ({ value: s.value, label: t(s.label) }));
  return (
    <>
      <ScopeNote>
        {fromCsv ? r.origin_note : t("err.pc.scores", { note: r.note, where })}
        {!fromCsv && r.threshold_note && r.threshold != null ? ` ${r.threshold_note}` : ""}
      </ScopeNote>
      <Panel className="p-2 sm:p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 px-2 pb-3">
          <h3 className="m-0 text-base font-semibold">{t("err.pc.title")}</h3>
          <Segmented label={t("err.pc.order")} options={sorts} value={sort} onChange={setSort} />
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("err.pc.caption")}</caption>
            <thead>
              <tr>
                {(["err.col.class", "err.col.samples", "err.col.precision", "err.col.recall", "err.col.f1"] as const).map((h, k) => (
                  <th key={h} scope="col" className={cn("sticky top-[var(--sticky-top)] h-9 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2", k < 1 ? "text-left" : k === 1 ? "text-right" : "text-left")}>
                    {t(h)}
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
        {t("err.pc.how")}
        {fromCsv ? "" : ` ${t("err.pc.howSupport")}`}
        {scope.source === "val" ? ` ${t("err.pc.howEpoch")}` : ""}
      </HowToRead>
      <TableDetails title={t("err.pc.table")} data={perClassTable(r)} />
      {r.trend.length > 0 ? (
        <section className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="m-0 text-base font-semibold">{t("err.pc.trend")}</h3>
            <Segmented label={t("err.pc.trendMetric")} options={METRICS} value={metric} onChange={setMetric} />
          </div>
          <ClassChips label={t("err.pc.trendClasses")} names={names} value={chosen} onChange={setPicked} max={8} />
          <ChartCard
            title={t("err.pc.byEpoch", { metric: t(TREND_LABELS[metric]) })}
            note={t("err.pc.trendNote", { n: chosen.length, where: r.threshold == null ? t("err.pc.trendArgmax") : scope.threshold != null ? t("err.pc.thr", { t: f2(r.threshold) }) : t("err.pc.trendRecorded") })}
            option={trend}
            label={t("err.pc.trendLabel", { metric: t(TREND_LABELS[metric]) })}
            table={trendTable(r, metric, chosen)}
          />
        </section>
      ) : (
        scope.source === "val" && <p className="m-0 text-ui text-ink-2">{t("err.pc.trendNeed")}</p>
      )}
    </>
  );
}
