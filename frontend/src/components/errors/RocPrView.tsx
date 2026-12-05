import { useMemo, useState } from "react";
import { prOption, rocOption, sweepOption, evolutionOption } from "../../lib/errorCharts";
import { themeFor } from "../../lib/charts";
import {
  BOOT_CHOICES,
  MACRO_LABELS,
  bootCost,
  curvesTable,
  defaultBoot,
  evolutionTable,
  f2,
  f3,
  firstClasses,
  fmtCount,
  intervalText,
  rocTable,
  sweepTable,
} from "../../lib/errors";
import { errorsApi, type CurvesResult, type DataChoice } from "../../lib/errorsApi";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { Check, Panel } from "../ui/primitives";
import { ClassChips, DataSwitch, LabelledSelect, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { TableDetails } from "./TableDetails";

/** ROC and PR: the curves of each class, the metrics against the threshold, intervals and the
 * per-class table. */
export function RocPrView() {
  const { id, scope, ov } = useErrors();
  const data: DataChoice = scope.data ?? "full";
  const n = scope.source === "test" ? (ov.n_test ?? 0) : data === "full" ? (ov.n_full ?? ov.n_monitored ?? 0) : (ov.n_monitored ?? 0);
  const [boot, setBoot] = useState<number | null>(null);
  const [perClassCi, setPerClassCi] = useState(false);
  const nBoot = boot ?? defaultBoot(n, ov.classes.length);
  const sc = { ...scope, data };
  const q = useErrorQuery(["curves", sc.source, sc.epoch, data, sc.threshold ?? null, nBoot, perClassCi], () => errorsApi.curves(id, sc, { nBoot, perClassCi }));
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <DataSwitch value={data} />
        {q.data?.sweep && q.data.threshold != null && <ThresholdSlider value={q.data.threshold} hint="Used by the table and the intervals below." />}
        <LabelledSelect label="Confidence intervals" value={nBoot} onChange={(v) => setBoot(Number(v))}>
          {BOOT_CHOICES.map((b) => (
            <option key={b} value={b}>
              {b === 0 ? "Off" : `${fmtCount(b)} resamples`}
            </option>
          ))}
        </LabelledSelect>
        <Check label="Intervals for each class" checked={perClassCi} disabled={nBoot === 0} onChange={(e) => setPerClassCi(e.target.checked)} />
      </div>
      {bootCost(n, ov.classes.length, nBoot) && <p className="m-0 text-ui text-ink-2">{bootCost(n, ov.classes.length, nBoot)}</p>}
      <Result q={q} what="the curves">
        {(r) => <Body r={r} />}
      </Result>
    </div>
  );
}

function Body({ r }: { r: CurvesResult }) {
  const { scope, ov } = useErrors();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const names = r.table.map((c) => c.name);
  const [picked, setPicked] = useState<string[] | null>(null);
  const shown = picked ?? firstClasses(names, 5);
  const roc = useMemo(() => rocOption(r, shown, theme), [r, shown, theme]);
  const pr = useMemo(() => prOption(r, shown, theme), [r, shown, theme]);
  const sweep = useMemo(() => sweepOption(r, theme), [r, theme]);
  const evolution = useMemo(() => (r.evolution ? evolutionOption(r.evolution, Object.keys(r.evolution.series), theme, scope.epoch) : null), [r.evolution, theme, scope.epoch]);
  const where = r.threshold == null ? "at the argmax decision" : `at threshold ${f2(r.threshold)}`;
  const classes = r.classes.length > 0;
  return (
    <>
      <ScopeNote>{r.note}</ScopeNote>
      <KpiStrip
        label="Area under the curves"
        items={[
          { label: "Macro AUC", value: f3(r.macro_auc), note: "Mean of the classes" },
          { label: "Micro AUC", value: f3(r.micro_auc), note: "Every sample and class pooled" },
          { label: "Macro AP", value: f3(r.macro_ap), note: "Average precision, mean of the classes" },
          { label: "Micro AP", value: f3(r.micro_ap), note: "Every sample and class pooled" },
        ]}
      />
      {r.task === "multiclass" && <p className="m-0 text-ui text-ink-2">One class against the rest: each curve treats a class as positive and all the others as negative.</p>}
      {classes && (
        <>
          <ClassChips label="Classes in the curves" names={names} value={shown} onChange={setPicked} max={8} />
          <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
            <ChartCard title="ROC" note="Dashed grey: all samples pooled. Dotted: chance." option={roc} label="ROC curves of the chosen classes" height={360} table={rocTable(r, "roc", shown)} />
            <ChartCard title="Precision and recall" note="Dashed grey: all samples pooled." option={pr} label="Precision-recall curves of the chosen classes" height={360} table={rocTable(r, "pr", shown)} />
          </div>
        </>
      )}
      {!classes && <p className="m-0 text-ui text-ink-2">With {fmtCount(ov.classes.length)} classes the curves of each one are left out; the pooled figures above still hold.</p>}
      <HowToRead>
        A curve closer to the top left corner of the ROC is better; the area under it (AUC) is the chance that a positive scores above a negative. Precision-recall matters when positives are rare: it
        ignores the many easy negatives that make the ROC look good. Click a name in the legend to hide a line.
      </HowToRead>
      {r.sweep ? (
        <ChartCard
          title="Metrics against the decision threshold"
          note={r.threshold_note ?? undefined}
          option={sweep}
          label="Macro F1, precision, sensitivity and specificity by threshold"
          height={320}
          table={sweepTable(r)}
        >
          {r.threshold_warning && <p className="m-0 pb-2 text-ui text-critical">{r.threshold_warning}</p>}
        </ChartCard>
      ) : (
        <p className="m-0 text-ui text-ink-2">Multiclass has no decision threshold (the prediction is the argmax): the table below uses the argmax.</p>
      )}
      {r.intervals && (
        <section className="flex flex-col gap-3">
          <h3 className="m-0 text-base font-semibold">Metrics with confidence intervals</h3>
          <KpiStrip
            label="Macro metrics with intervals"
            items={Object.entries(r.intervals.metrics).map(([k, v]) => ({
              label: MACRO_LABELS[k] ?? k,
              value: f3(v.estimate),
              note: v.lo != null && v.hi != null ? `[${f3(v.lo)}, ${f3(v.hi)}]` : undefined,
            }))}
          />
          <ScopeNote>
            {r.intervals.note} F1, sensitivity, specificity and accuracy {where}; AUC and AP do not depend on a threshold.
          </ScopeNote>
        </section>
      )}
      <Panel className="p-2 sm:p-4">
        <h3 className="m-0 px-2 pb-3 text-base font-semibold">Per class, {where}</h3>
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">Metrics of each class {where}</caption>
            <thead>
              <tr>
                {["Class", "Samples", "AUC", "AP", "F1", "Sensitivity", "Specificity", "Precision"].map((h, k) => (
                  <th key={h} scope="col" className={`sticky top-0 h-9 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2 ${k === 0 ? "text-left" : "text-right"}`}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {r.table.map((c) => (
                <tr key={c.name} className="hover:bg-surface-2">
                  <th scope="row" className="h-9 border-b border-rule-soft px-3 text-left font-normal [overflow-wrap:anywhere]">
                    {c.name}
                  </th>
                  <td className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">{fmtCount(c.support)}</td>
                  {(["auc", "ap", "f1", "sensitivity", "specificity"] as const).map((k) => (
                    <td key={k} className="h-9 border-b border-rule-soft px-3 text-right whitespace-nowrap tabular-nums">
                      {c.ci?.[k] ? intervalText(c.ci[k]) : f3(c[k])}
                    </td>
                  ))}
                  <td className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">{f3(c.precision)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <TableDetails title="Per-class metrics as a table" data={curvesTable(r)} />
      {evolution && r.evolution && (
        <ChartCard title="Evolution over the inspected epochs" note="Macro AUC and AP at each epoch. The dotted line is the epoch shown above." option={evolution} label="Macro AUC and AP by epoch" height={260} table={evolutionTable(r.evolution)} />
      )}
    </>
  );
}
