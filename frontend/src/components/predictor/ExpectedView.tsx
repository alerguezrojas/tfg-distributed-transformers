import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { api, type PredictorParams, type QualityView as Quality } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { priorOption, priorRows } from "../../lib/predictorCharts";
import type { MessageKey } from "../../i18n/en";
import { useT } from "../../i18n";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { queryStatus } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { EmptyState } from "../ui/primitives";
import { Block } from "./common";

/** What F1 to expect from the training: an empirical prior, not a measurement. */
export function ExpectedView({ params }: { params: PredictorParams }) {
  const t = useT();
  const q = useQuery({ queryKey: ["predictor-quality", params], queryFn: () => api.predictorQuality(params), placeholderData: keepPreviousData });
  return queryStatus(q, t("pred.q.what")) ?? (q.data && <Expected q={q.data} />);
}

function Expected({ q }: { q: Quality }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const option = useMemo(() => priorOption(q, theme), [q, theme]);
  return (
    <Block title={t("pred.q.expected")} note={q.prior_note}>
      <div className="flex flex-col gap-4">
        <KpiStrip
          label={t("pred.q.label")}
          items={[
            { label: t("pred.q.best"), value: q.expected_best_f1.toFixed(3), note: t("pred.q.bestNote", { band: q.band.toFixed(3), confidence: t(`pred.q.conf.${q.confidence}` as MessageKey) }) },
            { label: t("pred.q.bestEpoch"), value: String(q.best_epoch), note: t("pred.q.about") },
            { label: t("pred.q.early"), value: String(q.early_stop_epoch), note: t("pred.q.earlyNote") },
          ]}
        />
        <ChartCard title={t("pred.q.chart")} note={t("pred.q.chartNote")} option={option} label={t("pred.q.chartLabel")} table={priorRows(q)} height={280} />
        {!q.prior_applies && <EmptyState>{t("pred.q.notBen")}</EmptyState>}
      </div>
    </Block>
  );
}
