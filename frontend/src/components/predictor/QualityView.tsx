import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { api, type PredictorParams, type QualityView as Quality } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { fmtError, fmtPct, fmtShare } from "../../lib/predictor";
import { priorOption, priorRows } from "../../lib/predictorCharts";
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
  const q = useQuery({
    queryKey: ["predictor-quality", params],
    queryFn: () => api.predictorQuality(params),
    placeholderData: keepPreviousData,
    refetchInterval: (query) => (query.state.data?.running ? 4000 : false),
  });
  return queryStatus(q, "the quality") ?? (q.data && <Body q={q.data} />);
}

function Body({ q }: { q: Quality }) {
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const option = useMemo(() => priorOption(q, theme), [q, theme]);
  return (
    <div className="flex flex-col gap-10">
      <Block title="Expected F1" note={q.prior_note}>
        <div className="flex flex-col gap-4">
          <KpiStrip
            label="Expected quality"
            items={[
              { label: "Best validation F1", value: q.expected_best_f1.toFixed(3), note: `plus or minus ${q.band.toFixed(3)}, ${q.confidence} confidence` },
              { label: "Best epoch", value: String(q.best_epoch), note: "about" },
              { label: "Early stop", value: String(q.early_stop_epoch), note: "about, patience of 10 epochs" },
            ]}
          />
          <ChartCard title="Expected validation F1" note="A planning prior anchored to BigEarthNet runs, not a measurement." option={option} label="Expected validation F1 by epoch" table={priorRows(q)} height={280} />
          {!q.prior_applies && <EmptyState>This dataset is not BigEarthNet: read the curve as a starting point, not as something to compare a run with.</EmptyState>}
        </div>
      </Block>

      <ErrorBlock q={q} />
      <HowToRead>
        The first block says what to expect before training; it is a prior, so nothing was measured. The second compares the predicted epoch time with the real runs. Calibration is the one setup that set a constant of the predictor, so its error says little; validation is every other run, which the predictor never saw.
      </HowToRead>
    </div>
  );
}

function ErrorBlock({ q }: { q: Quality }) {
  return (
    <Block
      title="How far off the epoch time is"
      note={`Predicted against measured epoch time (training plus validation, first epoch left out), per GPU. Error is predicted minus measured over measured, so a positive median bias means the predictor is slower than the runs.${q.running ? ` Still checking the runs: ${q.done} of ${q.total}.` : ""}`}
    >
      {q.groups.length === 0 ? (
        <EmptyState>{q.running ? "Checking the runs of logs/ against the predictor..." : "No run has the data the predictor needs (GPU, dataset size, batch)."}</EmptyState>
      ) : (
        <Panel className="overflow-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">Error of the predicted epoch time by GPU and kind of run</caption>
            <thead>
              <tr>
                {["GPU", "Kind", "Runs", "Median error", "Bias", "Within 20 %"].map((h, i) => (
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
