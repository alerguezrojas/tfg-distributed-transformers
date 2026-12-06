import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { api, type PredictorParams, type QualityView as Quality } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { fmtError, fmtPct, fmtShare } from "../../lib/predictor";
import { priorOption, priorRows } from "../../lib/predictorCharts";
import { useT } from "../../i18n";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead, queryStatus } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { EmptyState, Panel, TD, TH } from "../ui/primitives";
import { cn } from "../../lib/utils";
import { Block } from "./common";

/** Two questions: what F1 to expect (an empirical prior, not a measurement) and how far the
 * predictor's epoch times have been from the runs that measured them, with the runs that set a
 * constant (calibration) apart from the ones that did not (validation). */
export function QualityView({ params }: { params: PredictorParams }) {
  const t = useT();
  const q = useQuery({
    queryKey: ["predictor-quality", params],
    queryFn: () => api.predictorQuality(params),
    placeholderData: keepPreviousData,
    refetchInterval: (query) => (query.state.data?.running ? 4000 : false),
  });
  return queryStatus(q, t("pred.q.what")) ?? (q.data && <Body q={q.data} />);
}

function Body({ q }: { q: Quality }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const option = useMemo(() => priorOption(q, theme), [q, theme]);
  return (
    <div className="flex flex-col gap-10">
      <Block title={t("pred.q.expected")} note={q.prior_note}>
        <div className="flex flex-col gap-4">
          <KpiStrip
            label={t("pred.q.label")}
            items={[
              { label: t("pred.q.best"), value: q.expected_best_f1.toFixed(3), note: t("pred.q.bestNote", { band: q.band.toFixed(3), confidence: q.confidence }) },
              { label: t("pred.q.bestEpoch"), value: String(q.best_epoch), note: t("pred.q.about") },
              { label: t("pred.q.early"), value: String(q.early_stop_epoch), note: t("pred.q.earlyNote") },
            ]}
          />
          <ChartCard title={t("pred.q.chart")} note={t("pred.q.chartNote")} option={option} label={t("pred.q.chartLabel")} table={priorRows(q)} height={280} />
          {!q.prior_applies && <EmptyState>{t("pred.q.notBen")}</EmptyState>}
        </div>
      </Block>

      <ErrorBlock q={q} />
      <HowToRead>
        {t("pred.q.howto")}
      </HowToRead>
    </div>
  );
}

function ErrorBlock({ q }: { q: Quality }) {
  const t = useT();
  return (
    <Block
      title={t("pred.q.errTitle")}
      note={q.running ? `${t("pred.q.errNote")} ${t("pred.q.errRunning", { done: q.done, total: q.total })}` : t("pred.q.errNote")}
    >
      {q.groups.length === 0 ? (
        <EmptyState>{q.running ? t("pred.q.checking") : t("pred.q.noData")}</EmptyState>
      ) : (
        <Panel className="overflow-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("pred.q.errCaption")}</caption>
            <thead>
              <tr>
                {[t("pred.q.hGpu"), t("pred.q.hKind"), t("pred.q.hRuns"), t("pred.q.hMedian"), t("pred.q.hBias"), t("pred.q.hWithin")].map((h, i) => (
                  <th key={h} scope="col" className={cn(TH, i === 0 && "pl-6", i > 1 && "text-right", i === 5 && "pr-6")}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {q.groups.map((g) => (
                <tr key={`${g.gpu}|${g.kind}`} className="group hover:bg-surface-2">
                  <td className={cn(TD, "pl-6 whitespace-nowrap")}>{g.gpu}</td>
                  <td className={cn(TD, "whitespace-nowrap")}>{g.kind}</td>
                  <td className={cn(TD, "text-right tabular-nums")}>{g.n}</td>
                  <td className={cn(TD, "text-right font-semibold tabular-nums")}>{fmtPct(g.median_abs_pct)}</td>
                  <td className={cn(TD, "text-right tabular-nums")}>{fmtError(g.mean_signed_pct)}</td>
                  <td className={cn(TD, "pr-6 text-right tabular-nums")}>{fmtShare(g.within_pct)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}
    </Block>
  );
}
