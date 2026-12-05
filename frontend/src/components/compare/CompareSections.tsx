import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { api, type CompareView } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { curvesMinusReference } from "../../lib/compare";
import {
  barsHeight,
  curveRows,
  curvesOption,
  energyOption,
  energyRows,
  energySentence,
  legendOf,
  metricsGrid,
  metricsHeight,
  metricsOption,
  metricsRows,
  perclassHeight,
  perclassOption,
  perclassRows,
  scalingOption,
  scalingRows,
  speedupBars,
  speedupOption,
  speedupRows,
} from "../../lib/compareCharts";
import { cn } from "../../lib/utils";
import { EmptyState, NoteList, Section, Segmented, Select } from "../ui/primitives";
import { ChartPanel, Legend } from "./ChartPanel";

/** What every section of the page needs of the comparison. */
export interface Ctx {
  view: CompareView;
  /** Names of the series, and of the single runs. */
  names: string[];
  runNames: string[];
  colors: string[];
  dark: boolean;
  /** The reference series, or null. */
  ref: number | null;
}

// -- Metrics at the best epoch -----------------------------------------------------------------------------

export function MetricsSection({ c }: { c: Ctx }) {
  const { view, names, colors, ref } = c;
  const diff = ref != null;
  const grid = useMemo(() => metricsGrid(view, names, ref), [view, names, ref]);
  const option = useMemo(() => metricsOption(grid, colors, themeFor(c.dark), diff), [grid, colors, c.dark, diff]);
  if (!grid.rows.length) return null;
  return (
    <Section
      title="Metrics at the best epoch"
      description={
        ref != null
          ? `Each metric minus the value of ${names[ref]}, at the epoch where each run peaked on ${view.metric_name}.`
          : `Every validation metric at the epoch where each run peaked on ${view.metric_name}. The best of each row is in bold.`
      }
    >
      <ChartPanel
        label="Validation metrics of each run at its best epoch"
        option={option}
        height={metricsHeight(grid.rows.length)}
        legend={legendOf(names, colors)}
        table={metricsRows(grid, diff)}
        csvName="compare_metrics.csv"
        tableOpen
        highlight={(r, col) => col > 0 && grid.rows[r]?.best === col - 1}
      />
    </Section>
  );
}

// -- Curves by epoch -------------------------------------------------------------------------------------------

export function CurvesSection({ c }: { c: Ctx }) {
  const { view, names, colors, ref } = c;
  const sets = view.curve_sets;
  const [picked, setPicked] = useState<string[] | null>(null);
  const [mode, setMode] = useState<"values" | "difference">("values");
  if (!sets.length) return null;
  const first = sets[0]!.key;
  const fallback = [first, ...(sets.some((s) => s.key === "val_loss") && first !== "val_loss" ? ["val_loss"] : [])];
  const chosen = (picked ?? fallback).filter((k) => sets.some((s) => s.key === k));
  const diff = ref != null && mode === "difference";
  const hasBand = view.series.some((s) => s.n > 1);
  return (
    <Section
      title="Curves by epoch"
      description={
        diff
          ? `Each run minus ${names[ref!]} at the same epoch, so a line above zero is ahead of the reference.`
          : hasBand
            ? "Every run over the epochs. A seed group is its mean with a band of one standard deviation."
            : "Every run over the epochs."
      }
    >
      <div className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
          <div role="group" aria-label="Metrics to draw" className="flex flex-wrap gap-2">
            {sets.map((s) => {
              const on = chosen.includes(s.key);
              return (
                <button
                  key={s.key}
                  type="button"
                  aria-pressed={on}
                  onClick={() => setPicked(on ? chosen.filter((k) => k !== s.key) : [...chosen, s.key])}
                  className={cn(
                    "min-h-[34px] cursor-pointer rounded-full px-3.5 text-ui font-medium whitespace-nowrap",
                    on ? "bg-surface text-accent shadow-[var(--pill-shadow)]" : "bg-surface-2 text-ink-2 hover:text-ink",
                  )}
                >
                  {s.label}
                </button>
              );
            })}
          </div>
          {ref != null && (
            <Segmented
              label="Curve values"
              options={[
                { value: "values", label: "Values" },
                { value: "difference", label: "Difference against the reference" },
              ]}
              value={mode}
              onChange={setMode}
            />
          )}
        </div>
        <Legend items={legendOf(names, colors, diff ? ref : null)} />
        {chosen.length === 0 && <EmptyState>Pick at least one metric to draw.</EmptyState>}
        <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,460px),1fr))] gap-4">
          {chosen.map((key) => {
            const set = sets.find((s) => s.key === key)!;
            const shown = diff ? curvesMinusReference(set, ref!) : set;
            return (
              <CurveChart key={key} c={c} set={shown} title={diff ? `${set.label}, difference` : set.label} diff={diff} />
            );
          })}
        </div>
      </div>
    </Section>
  );
}

function CurveChart({ c, set, title, diff }: { c: Ctx; set: CompareView["curve_sets"][number]; title: string; diff: boolean }) {
  const option = useMemo(() => curvesOption(set, c.names, c.colors, themeFor(c.dark), diff), [set, c.names, c.colors, c.dark, diff]);
  return (
    <ChartPanel
      title={title}
      label={`${title} by epoch`}
      option={option}
      height={300}
      table={curveRows(set, c.names)}
      csvName={`compare_${set.key}${diff ? "_difference" : ""}.csv`}
    />
  );
}

// -- Speed and efficiency -------------------------------------------------------------------------------------

export function SpeedSection({ c, ids, baseline, onBaseline }: { c: Ctx; ids: string[]; baseline: string | null; onBaseline: (id: string | null) => void }) {
  const { view, runNames, colors } = c;
  const q = useQuery({ queryKey: ["speedup", ids, baseline], queryFn: () => api.speedup(ids, baseline) });
  const sv = q.data;
  const bars = useMemo(() => (sv?.available ? speedupBars(sv, view, runNames) : []), [sv, view, runNames]);
  const bOption = useMemo(() => speedupOption(bars, themeFor(c.dark)), [bars, c.dark]);
  const sOption = useMemo(
    () => (sv?.scaling ? scalingOption(sv, view, runNames, colors, themeFor(c.dark)) : null),
    [sv, view, runNames, colors, c.dark],
  );

  let body;
  if (q.isPending) body = <p className="text-ink-2">Loading the speedup...</p>;
  else if (q.error) body = <EmptyState>Could not load the speedup: {q.error.message}</EmptyState>;
  else if (!sv?.available) body = <EmptyState>{sv?.reason ?? "Speedup needs two selected runs with epoch timing."}</EmptyState>;
  else {
    const notes = sv.notes.map((n) => ({ level: n.level === "warn" ? ("warn" as const) : ("info" as const), text: n.text }));
    const p = sv.prediction;
    const nameOf = (id: string) => runNames[view.runs.findIndex((r) => r.id === id)] ?? id;
    body = (
      <div className="flex flex-col gap-4">
        {sv.excluded > 0 && (
          <p className="m-0 text-ui text-ink-2">
            {sv.excluded} selected {sv.excluded === 1 ? "run has" : "runs have"} no epoch timing and {sv.excluded === 1 ? "is" : "are"} left out.
          </p>
        )}
        <ChartPanel
          label="Speedup of each run against the baseline"
          option={bOption}
          height={barsHeight(bars.length)}
          table={speedupRows(bars)}
          csvName="compare_speedup.csv"
          tableOpen
          note="Violet is faster than the baseline, orange slower, grey about the same. Mean epoch time over the epochs of each run."
        />
        {notes.length > 0 && <NoteList items={notes} />}
        {p && (
          <p className="m-0 max-w-3xl text-base">
            The benchmark predicted a 2-GPU speedup of <strong>{p.predicted.toFixed(2)}x</strong> for {nameOf(p.run_id)} and the run
            measured <strong>{p.measured.toFixed(2)}x</strong>: a prediction error of {p.error_pct >= 0 ? "+" : ""}
            {p.error_pct.toFixed(0)}%, {p.within ? "within" : "outside"} 15%.
          </p>
        )}
        {sv.scaling && sOption && (
          <ChartPanel
            title="Theoretical and measured scaling (minutes per epoch)"
            label="Epoch time against number of workers"
            option={sOption}
            height={320}
            table={scalingRows(sv, view, runNames)}
            csvName="compare_scaling.csv"
            note="The dashed line is perfect linear scaling from the baseline with identical workers; it holds for data parallelism only."
          />
        )}
      </div>
    );
  }
  const candidates = sv?.candidates ?? [];
  return (
    <Section
      title="Speed and efficiency"
      description="How much faster each run is than a baseline, measured on the mean time of an epoch."
      actions={
        candidates.length > 1 ? (
          <label className="flex items-center gap-2 text-ui text-ink-2">
            Baseline
            <Select value={sv?.baseline_id ?? ""} onChange={(e) => onBaseline(e.target.value)} aria-label="Baseline run">
              {candidates.map((id) => (
                <option key={id} value={id}>
                  {runNames[view.runs.findIndex((r) => r.id === id)] ?? id}
                </option>
              ))}
            </Select>
          </label>
        ) : undefined
      }
    >
      {body}
    </Section>
  );
}

// -- Energy ------------------------------------------------------------------------------------------------------------

export function EnergySection({ c }: { c: Ctx }) {
  const { view, runNames } = c;
  const option = useMemo(() => energyOption(view, runNames, themeFor(c.dark)), [view, runNames, c.dark]);
  if (!view.energy.length) return null;
  return (
    <Section title="Energy" description="Measured on the GPU with NVML; runs trained without energy measurement are not shown.">
      <ChartPanel
        label="Energy per run, training and evaluation"
        option={option}
        height={barsHeight(view.energy.length)}
        table={energyRows(view, runNames)}
        csvName="compare_energy.csv"
        note={energySentence(view, runNames)}
      />
    </Section>
  );
}

// -- F1 per class -------------------------------------------------------------------------------------------------------

export function ClassF1Section({ c }: { c: Ctx }) {
  const { view, runNames } = c;
  const option = useMemo(() => (view.perclass ? perclassOption(view, runNames, themeFor(c.dark)) : null), [view, runNames, c.dark]);
  if (!view.perclass || !option) return null;
  const never = view.perclass.never_detected;
  return (
    <Section title="Class by class" description="F1 of each class at the last epoch of each run. The classes a model barely detects stay pale.">
      <ChartPanel
        label="F1 per class and run"
        option={option}
        height={perclassHeight(view)}
        table={perclassRows(view, runNames)}
        csvName="compare_f1_per_class.csv"
        note={never.length ? `Never detected by any selected run (${never.length}): ${never.join(", ")}.` : undefined}
      />
    </Section>
  );
}
