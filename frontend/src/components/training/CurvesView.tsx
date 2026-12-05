import { useMemo } from "react";
import type { RunDetail, TrainingCurves } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { lrTable, lossTable, metricsTable, metricSeries } from "../../lib/training";
import { lossCurves, lrCurve, metricCurves } from "../../lib/trainingCharts";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";

/** Curves: every metric after each epoch, with the best epoch marked in all of them. */
export function CurvesView({ detail, curves }: { detail: RunDetail; curves: TrainingCurves }) {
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
          title="Loss"
          note={best != null ? `Best epoch ${best}` : undefined}
          option={loss}
          label="Training and validation loss by epoch"
          table={lossTable(detail)}
        />
        {hasMetrics && (
          <ChartCard
            title="Validation metrics"
            note={test != null ? `Dashed horizontal line: test ${detail.metric_name} ${test.toFixed(3)}` : undefined}
            option={metrics}
            label="Validation metrics by epoch"
            table={metricsTable(detail)}
          />
        )}
      </div>
      {lr && curves.lr && (
        <ChartCard
          title="Learning rate"
          option={lr}
          label="Learning rate by epoch"
          height={220}
          table={lrTable(curves.epochs, curves.lr)}
        />
      )}
      <HowToRead>
        Grey is training and pink validation loss; the thin vertical line marks the best epoch. A widening gap
        between the two losses means the model is starting to memorise. In the metrics chart the first colour is the
        main metric; click a name in the legend to hide a line.
      </HowToRead>
    </div>
  );
}
