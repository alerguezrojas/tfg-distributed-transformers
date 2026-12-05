import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import type { RunDetail } from "../../lib/api";
import { curveRows, lossOption, lossShadeFrom, metricOption, seriesOption, seriesRows, themeFor } from "../../lib/charts";
import { extraAuc } from "../../lib/overview";
import { useTheme } from "../../lib/theme";
import { fmtMetric } from "../../lib/utils";
import { ValueTable } from "../ValueTable";
import { EChart } from "../EChart";
import { Panel, Tabs } from "../ui/primitives";

type Kind = "metric" | "auc" | "loss";

/** The best value of a series and the epoch it was reached at. */
function highest(values: (number | null)[], epochs: number[]): { value: number; epoch: number } | null {
  let top: { value: number; epoch: number } | null = null;
  values.forEach((v, i) => {
    if (v != null && epochs[i] != null && (top == null || v > top.value)) top = { value: v, epoch: epochs[i] };
  });
  return top;
}

/** "How it learned": the validation metric, the AUC (when it is not the main metric) and the
 * loss per epoch in one window with pill tabs. The loss tab shades the epochs where the
 * validation loss rises, only when the verdict says so. */
export function LearningWindow({ detail }: { detail: RunDetail }) {
  const t = useT();
  const [kind, setKind] = useState<Kind>("metric");
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const shade = useMemo(() => lossShadeFrom(detail), [detail]);
  const auc = useMemo(() => extraAuc(detail), [detail]);
  const option = useMemo(() => {
    if (kind === "auc" && auc) return seriesOption(detail, auc, theme);
    return kind === "loss" ? lossOption(detail, theme, shade) : metricOption(detail, theme);
  }, [detail, theme, kind, shade, auc]);
  const { best_epoch: bestEpoch, best_metric: bestMetric } = detail.verdict;
  const tabs: (readonly [Kind, string])[] = [["metric", detail.metric_long_name]];
  if (auc) tabs.push(["auc", auc.label]);
  tabs.push(["loss", t("learn.loss")]);
  // A tab the run does not have (the data changed under an open page) falls back to the first.
  const shown: Kind = tabs.some(([k]) => k === kind) ? kind : "metric";

  let note = "";
  if (shown === "metric") {
    note = bestEpoch != null && bestMetric != null ? t("learn.best", { value: fmtMetric(bestMetric), epoch: bestEpoch }) : "";
  } else if (shown === "auc" && auc) {
    const at = detail.curves.findIndex((c) => c.epoch === bestEpoch);
    const value = at >= 0 ? auc.values[at] : null;
    const top = highest(auc.values, detail.curves.map((c) => c.epoch));
    if (value != null) {
      note = t("learn.at", { value: fmtMetric(value), epoch: bestEpoch ?? "" });
      if (top && top.value - value >= 0.0005) note += t("learn.highest", { value: fmtMetric(top.value), epoch: top.epoch });
    }
  } else if (shade != null) {
    note = t("learn.shaded");
  }
  const label =
    shown === "metric"
      ? t("learn.labelMetric", { metric: detail.metric_name })
      : shown === "auc" && auc
        ? t("learn.labelMetric", { metric: auc.label })
        : t("learn.labelLoss");
  const table = shown === "auc" && auc ? seriesRows(detail, auc) : curveRows(detail, shown === "loss" ? "loss" : "metric");

  return (
    <Panel className="overflow-hidden">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-rule-soft p-2.5">
        <Tabs label={t("learn.tabs")} tabs={tabs} value={shown} onChange={setKind} panelId="learning-panel" />
        {note && <p className="m-0 ml-auto pr-2.5 text-ui text-ink-2">{note}</p>}
      </div>
      <div role="tabpanel" id="learning-panel" aria-labelledby={`tab-${shown}`} className="px-3 pt-4 pb-2 sm:px-6">
        <EChart option={option} height={320} label={label} />
        <details className="pt-1 pb-3 text-ui text-ink-2">
          <summary className="w-fit cursor-pointer py-1 hover:text-ink">{t("common.showTable")}</summary>
          <div className="pt-2">
            <ValueTable data={table} caption={label} />
          </div>
        </details>
      </div>
    </Panel>
  );
}
