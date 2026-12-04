import { useMemo, useState } from "react";
import type { RunDetail } from "../../lib/api";
import { curveRows, lossOption, lossShadeFrom, metricOption, themeFor } from "../../lib/charts";
import { useTheme } from "../../lib/theme";
import { fmtMetric } from "../../lib/utils";
import { ValueTable } from "../ValueTable";
import { EChart } from "../EChart";
import { Panel, Tabs } from "../ui/primitives";

type Kind = "metric" | "loss";

/** "How it learned": the validation metric and the loss per epoch in one window with pill tabs.
 * The loss tab shades the epochs where the validation loss rises, only when the verdict says so. */
export function LearningWindow({ detail }: { detail: RunDetail }) {
  const [kind, setKind] = useState<Kind>("metric");
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const shade = useMemo(() => lossShadeFrom(detail), [detail]);
  const option = useMemo(
    () => (kind === "metric" ? metricOption(detail, theme) : lossOption(detail, theme, shade)),
    [detail, theme, kind, shade],
  );
  const { best_epoch: bestEpoch, best_metric: bestMetric } = detail.verdict;
  const tabs = [
    ["metric", detail.metric_long_name] as const,
    ["loss", "Loss"] as const,
  ];
  const note =
    kind === "metric"
      ? bestEpoch != null && bestMetric != null
        ? `Best ${fmtMetric(bestMetric)} at epoch ${bestEpoch}`
        : ""
      : shade != null
        ? "Shaded: validation loss rising"
        : "";
  const label =
    kind === "metric"
      ? `Validation ${detail.metric_name} by epoch`
      : "Training and validation loss by epoch";

  return (
    <Panel className="overflow-hidden">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-rule-soft p-2.5">
        <Tabs label="Curve" tabs={tabs} value={kind} onChange={setKind} panelId="learning-panel" />
        {note && <p className="m-0 ml-auto pr-2.5 text-ui text-ink-2">{note}</p>}
      </div>
      <div role="tabpanel" id="learning-panel" aria-labelledby={`tab-${kind}`} className="px-3 pt-4 pb-2 sm:px-6">
        <EChart option={option} height={320} label={label} />
        <details className="pt-1 pb-3 text-ui text-ink-2">
          <summary className="w-fit cursor-pointer py-1 hover:text-ink">Show the values as a table</summary>
          <div className="pt-2">
            <ValueTable data={curveRows(detail, kind)} caption={label} />
          </div>
        </details>
      </div>
    </Panel>
  );
}
