import { useMemo, useState } from "react";
import { themeFor } from "../../lib/charts";
import { operatingRocOption } from "../../lib/errorCharts";
import { BOOT_CHOICES, POINT_HELP, POINT_LABELS, cutoffTable, defaultThreshold, f3, fmtCount, operatingTable, twoByTwo } from "../../lib/errors";
import { errorsApi, type Criterion, type DataChoice, type OperatingResult } from "../../lib/errorsApi";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { Check, Input, Panel, Segmented } from "../ui/primitives";
import { DataSwitch, LabelledSelect, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { TableDetails } from "./TableDetails";
import { ValueTable } from "../ValueTable";

const CRITERION_LABELS: Record<Criterion, string> = {
  fixed: "Fixed threshold",
  validation: "Recorded threshold",
  sensitivity: "Target sensitivity",
  youden: "Best balance (Youden)",
};
const TARGETS = [0.8, 0.9, 0.95, 0.99];

/** Operating point: pick a threshold for one class and read what it costs and what it buys. */
export function OperatingView() {
  const { id, scope, ov } = useErrors();
  const data: DataChoice = scope.data ?? "full";
  const [cls, setCls] = useState(0);
  const [criterion, setCriterion] = useState<Criterion>("fixed");
  const [target, setTarget] = useState(0.9);
  const [ownPrevalence, setOwnPrevalence] = useState(false);
  const [prevalencePct, setPrevalencePct] = useState(10);
  const [boot, setBoot] = useState(200);
  const prevalence = ownPrevalence ? Math.min(Math.max(prevalencePct, 0.1), 99.9) / 100 : null;
  const sc = { ...scope, data };
  const q = useErrorQuery(["operating", sc.source, sc.epoch, data, sc.threshold ?? null, cls, criterion, target, prevalence, boot], () =>
    errorsApi.operating(id, sc, { cls, criterion, target, prevalence, nBoot: boot }),
  );
  const criteria = (q.data?.criteria ?? ["fixed", "sensitivity", "youden"]) as Criterion[];
  const chosen = criteria.includes(criterion) ? criterion : "fixed";
  const names = ov.classes;
  return (
    <div className="flex flex-col gap-6">
      {ov.task === "multiclass" && <p className="m-0 max-w-3xl text-ui text-ink-2">One class against the rest: the probability of the chosen class is thresholded, not the argmax.</p>}
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <DataSwitch value={data} />
        {names.length > 1 && (
          <LabelledSelect label="Class" value={cls} onChange={(v) => setCls(Number(v))}>
            {names.map((n, i) => (
              <option key={n} value={i}>
                {n}
              </option>
            ))}
          </LabelledSelect>
        )}
        <Segmented label="How the threshold is chosen" options={criteria.map((c) => ({ value: c, label: CRITERION_LABELS[c] }))} value={chosen} onChange={setCriterion} />
      </div>
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        {chosen === "fixed" && <ThresholdSlider value={scope.threshold ?? defaultThreshold(ov.threshold)} hint="Positive when the probability is above this." />}
        {chosen === "sensitivity" && (
          <LabelledSelect label="Sensitivity at least" value={target} onChange={(v) => setTarget(Number(v))}>
            {TARGETS.map((t) => (
              <option key={t} value={t}>
                {t.toFixed(2)}
              </option>
            ))}
          </LabelledSelect>
        )}
        <Check label="Set the prevalence" checked={ownPrevalence} onChange={(e) => setOwnPrevalence(e.target.checked)} />
        {ownPrevalence && (
          <label className="flex flex-col gap-1 text-ui">
            <span className="text-ink-2">Prevalence (%)</span>
            <Input type="number" min={0.1} max={99.9} step={0.1} value={prevalencePct} onChange={(e) => setPrevalencePct(Number(e.target.value))} className="w-28" />
          </label>
        )}
        <LabelledSelect label="Confidence intervals" value={boot} onChange={(v) => setBoot(Number(v))}>
          {BOOT_CHOICES.map((b) => (
            <option key={b} value={b}>
              {b === 0 ? "Off" : `${fmtCount(b)} resamples`}
            </option>
          ))}
        </LabelledSelect>
      </div>
      <Result q={q} what="the operating point">
        {(r) => <Body r={r} prevalenceSet={prevalence != null} />}
      </Result>
      {q.data && !q.data.available && q.data.cutoffs.length > 0 && <Cutoffs r={q.data} />}
    </div>
  );
}

function Body({ r, prevalenceSet }: { r: OperatingResult; prevalenceSet: boolean }) {
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const roc = useMemo(() => operatingRocOption(r.roc_x, r.roc_y, r.auc, r.point, r.threshold, theme), [r, theme]);
  const name = r.classes[r.cls] ?? "";
  const observed = r.prevalence_observed;
  const used = r.prevalence_used;
  return (
    <>
      <ScopeNote>{r.note}</ScopeNote>
      <section className="flex flex-col gap-3">
        <h3 className="m-0 text-base font-semibold">
          {name} at threshold {r.threshold?.toFixed(3)}
        </h3>
        <KpiStrip
          label={`Operating point of ${name}`}
          items={Object.keys(POINT_LABELS).map((k) => {
            const v = r.metrics[k];
            return { label: POINT_LABELS[k] ?? k, value: f3(v?.estimate), note: v?.lo != null && v.hi != null ? `[${f3(v.lo)}, ${f3(v.hi)}]` : undefined };
          })}
        />
        <ScopeNote>
          Prevalence in this data: {observed != null ? `${(observed * 100).toFixed(1)}%` : "-"} ({fmtCount(r.n)} samples). PPV and NPV use {prevalenceSet && used != null ? `${(used * 100).toFixed(1)}%, the one you set` : "that prevalence"}.
          {r.interval_note ? ` ${r.interval_note}` : ""}
          {r.interval_note && (r.criterion === "sensitivity" || r.criterion === "youden") ? " The threshold was chosen on these same data: the intervals are conditional on it and ignore the uncertainty of that choice." : ""}
        </ScopeNote>
        {r.threshold_note && <ScopeNote>{r.threshold_note}</ScopeNote>}
        {r.threshold_warning && <p className="m-0 text-ui text-critical">{r.threshold_warning}</p>}
      </section>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
        <Panel className="flex flex-col gap-3 p-4 sm:p-6">
          <h3 className="m-0 text-base font-semibold">What the model called, against the truth</h3>
          <ValueTable data={twoByTwo(r.counts)} caption="Calls of the model against the real class" />
          <dl className="m-0 grid gap-x-4 gap-y-1.5 text-ui sm:grid-cols-[auto_1fr]">
            {Object.keys(POINT_LABELS).map((k) => (
              <div key={k} className="contents">
                <dt className="font-medium">{POINT_LABELS[k]}</dt>
                <dd className="m-0 text-ink-2">{POINT_HELP[k]}</dd>
              </div>
            ))}
          </dl>
        </Panel>
        <ChartCard title={`ROC, ${name}`} note="The marked point is the threshold chosen above." option={roc} label={`ROC curve of ${name} with the operating point`} height={360} table={operatingTable(r)} />
      </div>
      <HowToRead>
        Raising the threshold flags fewer samples: fewer healthy ones are flagged (specificity rises) but more real positives are missed (sensitivity falls). Fix the threshold on validation data and apply it
        unchanged to test: choosing it on the data it is judged on makes the figures optimistic.
      </HowToRead>
      {r.cutoffs.length > 0 && <Cutoffs r={r} />}
    </>
  );
}

function Cutoffs({ r }: { r: OperatingResult }) {
  return (
    <section className="flex flex-col gap-3">
      <div>
        <h3 className="m-0 text-base font-semibold">Cut-offs by grade</h3>
        <p className="m-0 max-w-3xl text-ui text-ink-2">
          Each cut-off k turns the ordered classes into a yes-or-no question: the rule is "predicted grade is k or higher", and the AUC scores the chance of a grade k or higher.
        </p>
      </div>
      <TableDetails title="Cut-offs as a table" data={cutoffTable(r)} open />
    </section>
  );
}
