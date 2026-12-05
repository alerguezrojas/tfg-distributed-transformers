import { useMemo } from "react";
import { useT } from "../../i18n";
import type { RunDetail, TrainingCurves } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { lrTable, lossTable, metricsTable, metricSeries } from "../../lib/training";
import { lossCurves, lrCurve, metricCurves } from "../../lib/trainingCharts";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";

/** Curves: every metric after each epoch, with the best epoch marked in all of them. */
export function CurvesView({ detail, curves }: { detail: RunDetail; curves: TrainingCurves }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const loss = useMemo(() => lossCurves(detail, theme), [detail, theme]);
  const metrics = useMemo(() => metricCurves(detail, theme), [detail, theme]);
  const lr = useMemo(
    () => (curves.lr ? lrCurve(curves.epochs, curves.lr, detail.verdict.best_epoch, theme) : null),
    [curves, detail.verdict.best_epoch, theme],
  );
  const best = detail.verdict.best_epoch;
  const hasMetrics = metricSeries(detail).length > 0;
  const test = detail.run.test;
  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
        <ChartCard
          title={t("learn.loss")}
          note={best != null ? t("curves.best", { n: best }) : undefined}
          option={loss}
          label={t("learn.labelLoss")}
          table={lossTable(detail)}
        />
        {hasMetrics && (
          <ChartCard
            title={t("curves.metrics")}
            note={test != null ? t("curves.testLine", { metric: detail.metric_name, value: test.toFixed(3) }) : undefined}
            option={metrics}
            label={t("curves.metricsLabel")}
            table={metricsTable(detail)}
          />
        )}
      </div>
      {lr && curves.lr && (
        <ChartCard
          title={t("curves.lr")}
          option={lr}
          label={t("curves.lrLabel")}
          height={220}
          table={lrTable(curves.epochs, curves.lr)}
        />
      )}
      <HowToRead>
        {t("curves.how")}
      </HowToRead>
    </div>
  );
}
