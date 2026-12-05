import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { api, type PredictorParams, type PredictorScalingView } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { speedupOption, scalingRows } from "../../lib/predictorCharts";
import { useTheme } from "../../lib/theme";
import { useT } from "../../i18n";
import { cn } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { HowToRead, queryStatus } from "../inside/common";
import { EmptyState, Panel, TD, TH } from "../ui/primitives";
import { Block } from "./common";

/** How the job scales from one to eight GPUs and what the hours cost in the cloud. */
export function ScalingView({ params }: { params: PredictorParams }) {
  const t = useT();
  const q = useQuery({ queryKey: ["predictor-scaling", params], queryFn: () => api.predictorScaling(params), placeholderData: keepPreviousData });
  return queryStatus(q, t("pred.s.what")) ?? (q.data && <Body s={q.data} />);
}

function Body({ s }: { s: PredictorScalingView }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const option = useMemo(() => speedupOption(s, theme), [s, theme]);
  return (
    <div className="flex flex-col gap-10">
      <Block title={t("pred.s.title")} note={s.note || t("pred.s.fallback")}>
        <ChartCard title={t("pred.s.chart")} option={option} label={t("pred.s.chartLabel")} table={scalingRows(s)} height={300} />
      </Block>
      <Block
        title={t("pred.s.cloud")}
        note={t("pred.s.cloudNote", { hours: s.gpu_hours.toFixed(1) })}
      >
        {s.cost.length === 0 ? (
          <EmptyState>{t("pred.s.noPrice")}</EmptyState>
        ) : (
          <Panel className="overflow-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <caption className="sr-only">{t("pred.s.costCaption")}</caption>
              <thead>
                <tr>
                  {[t("pred.cost.provider"), t("pred.cost.gpu"), t("pred.cost.price"), t("pred.cost.cost")].map((h, i) => (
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
      <HowToRead>{t("pred.s.howto")}</HowToRead>
    </div>
  );
}
