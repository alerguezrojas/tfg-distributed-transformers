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
import { boldParts, useT } from "../../i18n";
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
  const t = useT();
  const { view, names, colors, ref } = c;
  const diff = ref != null;
  const grid = useMemo(() => metricsGrid(view, names, ref), [view, names, ref]);
  const option = useMemo(() => metricsOption(grid, colors, themeFor(c.dark), diff), [grid, colors, c.dark, diff]);
  if (!grid.rows.length) return null;
  return (
    <Section
      title={t("cmp.metrics.title")}
      description={
        ref != null
          ? t("cmp.metrics.descDiff", { name: names[ref], metric: view.metric_name })
          : t("cmp.metrics.desc", { metric: view.metric_name })
      }
    >
      <ChartPanel
        label={t("cmp.metrics.label")}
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
  const t = useT();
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
      title={t("cmp.curves.title")}
      description={
        diff
          ? t("cmp.curves.descDiff", { name: names[ref!] })
          : hasBand
            ? t("cmp.curves.descBand")
            : t("cmp.curves.desc")
      }
    >
      <div className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
          <div role="group" aria-label={t("cmp.curves.pick")} className="flex flex-wrap gap-2">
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
              label={t("cmp.curves.values")}
              options={[
                { value: "values", label: t("cmp.curves.valuesOpt") },
                { value: "difference", label: t("cmp.curves.diffOpt") },
              ]}
              value={mode}
              onChange={setMode}
            />
          )}
        </div>
        <Legend items={legendOf(names, colors, diff ? ref : null)} />
        {chosen.length === 0 && <EmptyState>{t("cmp.curves.none")}</EmptyState>}
        <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,460px),1fr))] gap-4">
          {chosen.map((key) => {
            const set = sets.find((s) => s.key === key)!;
            const shown = diff ? curvesMinusReference(set, ref!) : set;
            return (
              <CurveChart key={key} c={c} set={shown} title={diff ? t("cmp.curves.diffTitle", { title: set.label }) : set.label} diff={diff} />
            );
          })}
        </div>
      </div>
    </Section>
  );
}

function CurveChart({ c, set, title, diff }: { c: Ctx; set: CompareView["curve_sets"][number]; title: string; diff: boolean }) {
  const t = useT();
  const option = useMemo(() => curvesOption(set, c.names, c.colors, themeFor(c.dark), diff), [set, c.names, c.colors, c.dark, diff]);
  return (
    <ChartPanel
      title={title}
      label={t("cmp.curves.byEpoch", { title })}
      option={option}
      height={300}
      table={curveRows(set, c.names)}
      csvName={`compare_${set.key}${diff ? "_difference" : ""}.csv`}
    />
  );
}

// -- Speed and efficiency -------------------------------------------------------------------------------------

export function SpeedSection({ c, ids, baseline, onBaseline }: { c: Ctx; ids: string[]; baseline: string | null; onBaseline: (id: string | null) => void }) {
  const t = useT();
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
  if (q.isPending) body = <p className="text-ink-2">{t("cmp.speed.loading")}</p>;
  else if (q.error) body = <EmptyState>{t("cmp.speed.error", { message: q.error.message })}</EmptyState>;
  else if (!sv?.available) body = <EmptyState>{sv?.reason ?? t("cmp.speed.needs")}</EmptyState>;
  else {
    const notes = sv.notes.map((n) => ({ level: n.level === "warn" ? ("warn" as const) : ("info" as const), text: n.text }));
    const p = sv.prediction;
    const nameOf = (id: string) => runNames[view.runs.findIndex((r) => r.id === id)] ?? id;
    body = (
      <div className="flex flex-col gap-4">
        {sv.excluded > 0 && (
          <p className="m-0 text-ui text-ink-2">
            {t(sv.excluded === 1 ? "cmp.speed.excludedOne" : "cmp.speed.excludedMany", { n: sv.excluded })}
          </p>
        )}
        <ChartPanel
          label={t("cmp.speed.label")}
          option={bOption}
          height={barsHeight(bars.length)}
          table={speedupRows(bars)}
          csvName="compare_speedup.csv"
          tableOpen
          note={t("cmp.speed.note")}
        />
        {notes.length > 0 && <NoteList items={notes} />}
        {p && (
          <p className="m-0 max-w-3xl text-base">
            {boldParts(
              t("cmp.speed.prediction", {
                predicted: p.predicted.toFixed(2),
                name: nameOf(p.run_id),
                measured: p.measured.toFixed(2),
                error: `${p.error_pct >= 0 ? "+" : ""}${p.error_pct.toFixed(0)}`,
                verdict: p.within ? t("cmp.speed.within") : t("cmp.speed.outside"),
              }),
            )}
          </p>
        )}
        {sv.scaling && sOption && (
          <ChartPanel
            title={t("cmp.speed.scalingTitle")}
            label={t("cmp.speed.scalingLabel")}
            option={sOption}
            height={320}
            table={scalingRows(sv, view, runNames)}
            csvName="compare_scaling.csv"
            note={t("cmp.speed.scalingNote")}
          />
        )}
      </div>
    );
  }
  const candidates = sv?.candidates ?? [];
  return (
    <Section
      title={t("cmp.speed.title")}
      description={t("cmp.speed.desc")}
      actions={
        candidates.length > 1 ? (
          <label className="flex items-center gap-2 text-ui text-ink-2">
            {t("cmp.speed.baseline")}
            <Select value={sv?.baseline_id ?? ""} onChange={(e) => onBaseline(e.target.value)} aria-label={t("cmp.speed.baselineRun")}>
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
  const t = useT();
  const { view, runNames } = c;
  const option = useMemo(() => energyOption(view, runNames, themeFor(c.dark)), [view, runNames, c.dark]);
  if (!view.energy.length) return null;
  return (
    <Section title={t("cmp.energy.title")} description={t("cmp.energy.desc")}>
      <ChartPanel
        label={t("cmp.energy.label")}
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
  const t = useT();
  const { view, runNames } = c;
  const option = useMemo(() => (view.perclass ? perclassOption(view, runNames, themeFor(c.dark)) : null), [view, runNames, c.dark]);
  if (!view.perclass || !option) return null;
  const never = view.perclass.never_detected;
  return (
    <Section title={t("cmp.class.title")} description={t("cmp.class.desc")}>
      <ChartPanel
        label={t("cmp.class.label")}
        option={option}
        height={perclassHeight(view)}
        table={perclassRows(view, runNames)}
        csvName="compare_f1_per_class.csv"
        note={never.length ? t("cmp.class.never", { n: never.length, names: never.join(", ") }) : undefined}
      />
    </Section>
  );
}
