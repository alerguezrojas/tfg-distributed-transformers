import { useMemo, useState } from "react";
import { themeFor } from "../../lib/charts";
import { groupOption } from "../../lib/errorCharts";
import { SUBGROUP_LABELS, SUBGROUP_METRICS, gapSentence, gapTable, groupCell, groupTable, type SubgroupMetric, fmtCount } from "../../lib/errors";
import { errorsApi, type SubgroupResult } from "../../lib/errorsApi";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { Input, Panel } from "../ui/primitives";
import { LabelledSelect, NumberSlider, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { TableDetails } from "./TableDetails";

const BOOTS = [0, 200, 1000];

/** Subgroups: the same metrics for each centre, sex or age band, and the gap between them. */
export function SubgroupsView() {
  const { id, scope, ov } = useErrors();
  const [variable, setVariable] = useState<string | null>(null);
  const [bins, setBins] = useState(4);
  const [minSize, setMinSize] = useState(20);
  const [boot, setBoot] = useState(200);
  const q = useErrorQuery(["subgroups", scope.source, scope.epoch, scope.threshold ?? null, variable, bins, minSize, boot], () =>
    errorsApi.subgroups(id, scope, { variable, bins, minSize, nBoot: boot }),
  );
  const variables = q.data?.variables ?? ov.groups;
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        {variables.length > 0 && (
          <LabelledSelect label="Variable" value={variable ?? q.data?.variable ?? variables[0] ?? ""} onChange={setVariable}>
            {variables.map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </LabelledSelect>
        )}
        <NumberSlider label="Bands for numeric variables" min={2} max={8} step={1} value={bins} onCommit={setBins} format={(v) => String(v)} hint="A variable with many values (age) is cut in bands of equal size." />
        {ov.task !== "multiclass" && q.data?.threshold != null && <ThresholdSlider value={q.data.threshold} />}
        <label className="flex flex-col gap-1 text-ui">
          <span className="text-ink-2">Minimum group size</span>
          <Input type="number" min={1} max={1000} value={minSize} onChange={(e) => setMinSize(Math.max(1, Number(e.target.value) || 1))} className="w-28" />
        </label>
        <LabelledSelect label="Confidence intervals" value={boot} onChange={(v) => setBoot(Number(v))}>
          {BOOTS.map((b) => (
            <option key={b} value={b}>
              {b === 0 ? "Off" : `${fmtCount(b)} resamples`}
            </option>
          ))}
        </LabelledSelect>
      </div>
      <Result q={q} what="the subgroups">
        {(r) => <Body r={r} />}
      </Result>
    </div>
  );
}

function Body({ r }: { r: SubgroupResult }) {
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const [metric, setMetric] = useState<SubgroupMetric>("auc");
  const option = useMemo(() => groupOption(r, metric, SUBGROUP_LABELS[metric], theme), [r, metric, theme]);
  const rows = [...(r.overall ? [r.overall] : []), ...r.groups];
  return (
    <>
      <ScopeNote>
        {r.note} {r.interval_note ?? "No intervals: point estimates only."}
      </ScopeNote>
      <Panel className="p-2 sm:p-4">
        <h3 className="m-0 px-2 pb-3 text-base font-semibold">Metrics by {r.variable}</h3>
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">Metrics of each group of {r.variable}</caption>
            <thead>
              <tr>
                {["Group", "Samples", ...SUBGROUP_METRICS.map((m) => SUBGROUP_LABELS[m])].map((h, k) => (
                  <th key={h} scope="col" className={cn("sticky top-0 h-9 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2", k === 0 ? "text-left" : "text-right")}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((g, i) => (
                <tr key={g.group} className={cn("hover:bg-surface-2", g.small && "text-ink-2")}>
                  <th scope="row" className={cn("h-9 border-b border-rule-soft px-3 text-left [overflow-wrap:anywhere]", i === 0 && r.overall ? "font-semibold" : "font-normal")}>
                    {g.group}
                  </th>
                  <td className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">
                    {fmtCount(g.n)}
                    {g.small ? " (small)" : ""}
                  </td>
                  {SUBGROUP_METRICS.map((m) => (
                    <td key={m} className="h-9 border-b border-rule-soft px-3 text-right whitespace-nowrap tabular-nums">
                      {groupCell(g, m)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <p className="m-0 max-w-3xl text-ui text-ink-2">{gapSentence(r)}</p>
      <TableDetails title="Gap between the groups" data={gapTable(r)} open />
      <TableDetails title="Metrics by group as a table" data={groupTable(r)} />
      <ChartCard
        title={`${SUBGROUP_LABELS[metric]} by ${r.variable}`}
        note="Dashed line: all samples. Whiskers: the interval, when it was asked for. Groups below the minimum size are left out."
        option={option}
        label={`${SUBGROUP_LABELS[metric]} of each group`}
        height={300}
        table={{ header: ["Group", "Samples", SUBGROUP_LABELS[metric]], rows: r.groups.map((g) => [g.group, String(g.n), groupCell(g, metric)]) }}
      >
        <div role="group" aria-label="Metric to plot" className="flex flex-wrap gap-1.5 pb-2">
          {SUBGROUP_METRICS.map((m) => (
            <button
              key={m}
              type="button"
              aria-pressed={m === metric}
              onClick={() => setMetric(m)}
              className={cn("min-h-8 cursor-pointer rounded-full px-3 text-ui", m === metric ? "bg-accent-soft font-medium text-accent" : "bg-surface-2 text-ink-2 hover:text-ink")}
            >
              {SUBGROUP_LABELS[m]}
            </button>
          ))}
        </div>
      </ChartCard>
      <HowToRead>
        A model can do well overall and fail on one group. Compare each group with the line for all samples and look at how wide the interval is: with few samples a gap may be noise. For ECE, lower is better; for the
        others, higher.
      </HowToRead>
    </>
  );
}
