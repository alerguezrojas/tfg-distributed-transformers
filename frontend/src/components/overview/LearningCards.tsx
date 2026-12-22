import { useMemo, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { MetricSeries, RunDetail } from "../../lib/api";
import { curveRows, lossOption, lossShadeFrom, metricOption, seriesOption, seriesRows, themeFor, tintTheme } from "../../lib/charts";
import { extraAuc } from "../../lib/overview";
import { useTheme } from "../../lib/theme";
import { cn, fmtMetric } from "../../lib/utils";
import { EChart } from "../EChart";
import { Segmented, Titled } from "../ui/primitives";
import { ValueTable, type TableData } from "../ValueTable";
import { Figure } from "./Figure";
import type { Kpi } from "./KpiStrip";

type Kind = "metric" | "auc";

/** "How it learned" in two cards: the validation metric (and the AUC, when it is another one) with
 * the rest of the metrics beside its curve, and the loss. The tint of each card says which is which
 * (index.css), so the curve needs no colour of its own. */
export function LearningCards({ detail, kpis }: { detail: RunDetail; kpis: Kpi[] }) {
  const t = useT();
  const { dark } = useTheme();
  const auc = useMemo(() => extraAuc(detail), [detail]);
  const [kind, setKind] = useState<Kind>("metric");
  // A tab the run does not have (the data changed under an open page) falls back to the metric.
  const series = kind === "auc" ? auc : undefined;
  const [main, ...rest] = kpis;
  const metricOpt = useMemo(() => {
    const theme = tintTheme(themeFor(dark), "metric");
    return series ? seriesOption(detail, series, theme) : metricOption(detail, theme);
  }, [detail, dark, series]);
  const shade = useMemo(() => lossShadeFrom(detail), [detail]);
  const lossOpt = useMemo(() => lossOption(detail, tintTheme(themeFor(dark), "loss"), shade), [detail, dark, shade]);
  if (detail.curves.length === 0) return null;

  const shown = series ? kpis.find((k) => k.label === series.label) : main;
  const others = series ? kpis.filter((k) => k !== shown) : rest;
  const metricLabel = t("learn.labelMetric", { metric: series?.label ?? detail.metric_name });
  const loss = lossFigure(detail, t);
  const best = detail.verdict.best_epoch;
  return (
    <section id="learned" aria-label={t("overview.learned")} className="grid gap-4 lg:grid-cols-3">
      <h2 className="sr-only">{t("overview.learned")}</h2>
      <Card tint="tint-metric" className="lg:col-span-2">
        <CardHead title={series ? t("kpi.validation", { metric: series.label }) : t("kpi.validation", { metric: detail.metric_name })} help={t("overview.learnedDesc", { metric: detail.metric_name })}>
          {auc && (
            <Segmented<Kind>
              label={t("learn.tabs")}
              options={[
                { value: "metric", label: detail.metric_name },
                { value: "auc", label: auc.label },
              ]}
              value={series ? "auc" : "metric"}
              onChange={setKind}
            />
          )}
        </CardHead>
        <div className="grid grid-cols-1 gap-x-7 gap-y-5 md:grid-cols-[minmax(0,1fr)_15rem]">
          <div className="min-w-0">
            {shown && <Figure of={shown} more={series && best != null ? higherElsewhere(detail, series, best, t) : undefined} />}
            <EChart option={metricOpt} height={270} label={metricLabel} />
          </div>
          {others.length > 0 && (
            <div className="md:border-l md:border-rule md:pl-6">
              <Others items={others} />
            </div>
          )}
        </div>
        <CardFoot table={series ? seriesRows(detail, series) : curveRows(detail, "metric")} caption={metricLabel}>
          {detail.curves.length > 1 && (
            <Link to={`/runs/${detail.run.id}/training?view=replay`} className="text-ui">
              {t("replay.open")}
            </Link>
          )}
        </CardFoot>
      </Card>

      <Card tint="tint-loss">
        <CardHead title={t("chart.valLoss")} />
        {loss && <Figure of={loss} />}
        <EChart option={lossOpt} height={236} label={t("learn.labelLoss")} />
        {shade != null && <p className="m-0 text-xs text-ink-2">{t("learn.shaded")}</p>}
        <CardFoot table={curveRows(detail, "loss")} caption={t("learn.labelLoss")} />
      </Card>
    </section>
  );
}

/** ", highest 0.921 at epoch 9" when a secondary metric peaks at another epoch than the run's best. */
function higherElsewhere(detail: RunDetail, series: MetricSeries, best: number, t: ReturnType<typeof useT>): string {
  let top: { value: number; epoch: number } | null = null;
  let here: number | null = null;
  detail.curves.forEach((c, i) => {
    const value = series.values[i];
    if (value == null) return;
    if (c.epoch === best) here = value;
    if (top == null || value > top.value) top = { value, epoch: c.epoch };
  });
  const peak = top as { value: number; epoch: number } | null;
  if (peak == null || here == null || peak.value - here < 0.0005) return "";
  return t("learn.highest", { value: fmtMetric(peak.value), epoch: peak.epoch });
}

/** The validation loss at the best epoch of the metric (the checkpoint that is kept), and its
 * change since the first one. */
function lossFigure(detail: RunDetail, t: ReturnType<typeof useT>): Kpi | null {
  const known = detail.curves.filter((c) => c.val_loss != null);
  const at = known.find((c) => c.epoch === detail.verdict.best_epoch) ?? known[known.length - 1];
  const first = known[0];
  if (at?.val_loss == null || first?.val_loss == null) return null;
  const label = t("chart.valLoss");
  const value = fmtMetric(at.val_loss);
  if (at.epoch <= first.epoch) return { label, value, note: t("kpi.atEpoch", { epoch: at.epoch }) };
  return { label, value, from: { epoch: first.epoch, value: fmtMetric(first.val_loss), at: at.epoch } };
}

/** The rest of the metrics at the best epoch, beside their value at the first one. */
function Others({ items }: { items: Kpi[] }) {
  const t = useT();
  const ends = items.find((k) => k.from)?.from;
  return (
    <table className="w-full border-collapse text-ui">
      <thead>
        <tr className="text-xs text-ink-2">
          <th scope="col" className="pb-1.5 text-left font-normal">{t("learn.others")}</th>
          {ends && <th scope="col" className="pb-1.5 pl-3 text-right font-normal">{t("inblock.epoch", { n: ends.epoch })}</th>}
          <th scope="col" className="pb-1.5 pl-3 text-right font-normal">{ends && t("inblock.epoch", { n: ends.at })}</th>
        </tr>
      </thead>
      <tbody>
        {items.map((k) => (
          <tr key={k.label}>
            <th scope="row" className="border-t border-rule py-2 text-left font-normal">{k.label}</th>
            {/* Only under a heading that is true for this row (each figure keeps its own epochs). */}
            {ends && <td className="border-t border-rule py-2 pl-3 text-right text-ink-2">{k.from?.epoch === ends.epoch ? k.from.value : ""}</td>}
            <td className="border-t border-rule py-2 pl-3 text-right font-medium">{k.value}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Card({ tint, className, children }: { tint: string; className?: string; children: ReactNode }) {
  return <article className={cn("panel flex min-w-0 flex-col gap-3 p-5", tint, className)}>{children}</article>;
}

function CardHead({ title, help, children }: { title: string; help?: string; children?: ReactNode }) {
  return (
    <div className="flex min-h-8 flex-wrap items-center justify-between gap-x-4 gap-y-2">
      <Titled as="h3" title={title} help={help} className="text-base font-semibold" />
      {children}
    </div>
  );
}

/** The values as a table, folded, and what else the card leads to. */
function CardFoot({ table, caption, children }: { table: TableData; caption: string; children?: ReactNode }) {
  const t = useT();
  return (
    <div className="mt-auto flex flex-wrap items-start justify-between gap-x-6 gap-y-1">
      <details className="text-ui text-ink-2 open:basis-full">
        <summary className="w-fit cursor-pointer hover:text-ink">{t("common.showTable")}</summary>
        <div className="pt-3">
          <ValueTable data={table} caption={caption} />
        </div>
      </details>
      {children}
    </div>
  );
}
