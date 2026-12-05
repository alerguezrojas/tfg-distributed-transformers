import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { api, type PredictorParams, type PredictorScalingView } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { speedupOption, scalingRows } from "../../lib/predictorCharts";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { HowToRead, queryStatus } from "../inside/common";
import { EmptyState, Panel, TD, TH } from "../ui/primitives";
import { Block } from "./common";

/** How the job scales from one to eight GPUs and what the hours cost in the cloud. */
export function ScalingView({ params }: { params: PredictorParams }) {
  const q = useQuery({ queryKey: ["predictor-scaling", params], queryFn: () => api.predictorScaling(params), placeholderData: keepPreviousData });
  return queryStatus(q, "the scaling") ?? (q.data && <Body s={q.data} />);
}

function Body({ s }: { s: PredictorScalingView }) {
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const option = useMemo(() => speedupOption(s, theme), [s, theme]);
  return (
    <div className="flex flex-col gap-10">
      <Block title="Scaling from 1 to 8 GPUs" note={s.note || "The curve flattens when the disk or the gradient sync takes longer than the compute of one GPU."}>
        <ChartCard title="Speedup against one GPU" option={option} label="Predicted speedup by number of GPUs" table={scalingRows(s)} height={300} />
      </Block>
      <Block
        title="Cost in the cloud"
        note={`The configuration bills ${s.gpu_hours.toFixed(1)} GPU-hours (training and validation time, times the GPUs of a data-parallel run). Prices are approximate on-demand rates and the time is scaled by each card's speed.`}
      >
        {s.cost.length === 0 ? (
          <EmptyState>No provider has a price for this GPU.</EmptyState>
        ) : (
          <Panel className="overflow-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <caption className="sr-only">Cloud cost of the configuration by provider</caption>
              <thead>
                <tr>
                  {["Provider", "GPU", "Price per hour", "Cost"].map((h, i) => (
                    <th key={h} scope="col" className={cn(TH, i === 0 && "pl-6", i > 1 && "text-right", i === 3 && "pr-6")}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {s.cost.map((c) => (
                  <tr key={`${c.provider}|${c.gpu}`} className="group hover:bg-surface-2">
                    <td className={cn(TD, "pl-6")}>{c.provider}</td>
                    <td className={TD}>{c.gpu}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>${c.usd_per_hour.toFixed(2)}</td>
                    <td className={cn(TD, "pr-6 text-right font-semibold tabular-nums")}>${c.cost_usd.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        )}
      </Block>
      <HowToRead>The dashed line is perfect scaling: twice the GPUs, half the time. The distance to it is what the disk and the gradient sync cost. The cheapest row is the one with the fewest billed hours, which is not always the fastest card.</HowToRead>
    </div>
  );
}
