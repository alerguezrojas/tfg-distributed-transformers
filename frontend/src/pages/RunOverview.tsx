import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../lib/live";
import { useOutletContext } from "react-router-dom";
import { Page } from "../components/Layout";
import { t, useT } from "../i18n";
import { CaseViewer } from "../components/overview/CaseViewer";
import { ClassSection } from "../components/overview/ClassSection";
import { InsideBlock } from "../components/overview/InsideBlock";
import type { Kpi } from "../components/overview/KpiStrip";
import { LearningCards } from "../components/overview/LearningCards";
import { PredictLink } from "../components/predictor/PredictLink";
import { RunDetailsSection } from "../components/overview/RunDetailsSection";
import { NoteList, type Tone } from "../components/ui/primitives";
import { SectionNav } from "../components/ui/SectionNav";
import { api, type ClassReport, type RunDetail } from "../lib/api";
import { fmtEnergy } from "../lib/details";
import { runHeading } from "../lib/names";
import { kpiBand } from "../lib/overview";
import { fmtDate, fmtDuration, fmtMetric } from "../lib/utils";

/** The figures of the run (see ``kpiBand``): the first is the main metric. */
export function runKpis(d: RunDetail, report?: ClassReport | null): Kpi[] {
  return kpiBand(d, report).map((k) => ({
    label: k.label,
    value: k.value,
    note: k.note,
    delta: k.delta,
    from: k.from,
  }));
}

/** The short facts under the lead: when, where and how long. Only what the run has. */
export function runFacts(d: RunDetail): [string, string][] {
  const { run } = d;
  const strategy = d.settings.find((s) => s.name === "Strategy")?.value ?? run.mode;
  const facts: [string, string][] = [
    [t("overview.started"), fmtDate(run.started_at)],
    [t("overview.env"), run.env],
    [t("overview.strategy"), strategy],
    [
      t("overview.epochs"),
      run.planned_epochs ? t("overview.epochsOf", { done: run.epochs_done, planned: run.planned_epochs }) : String(run.epochs_done),
    ],
  ];
  if (run.duration_s != null) facts.push([t("overview.duration"), fmtDuration(run.duration_s)]);
  if (run.energy_kwh != null) facts.push([t("overview.energy"), fmtEnergy(run.energy_kwh)]);
  if (run.test != null) facts.push([t("overview.test", { metric: d.metric_name }), fmtMetric(run.test)]);
  return facts;
}

/** The notes of the verdict: serious problems with the warning icon (critical if the run
 * failed), the rest as plain notes. */
export function problemNotes(d: RunDetail): { level: Tone; text: string }[] {
  return d.verdict.problems.map((text, i) => ({
    level: d.verdict.problem_levels[i] !== "serious" ? ("info" as const) : d.verdict.tone === "error" ? ("error" as const) : ("warn" as const),
    text,
  }));
}

/** The sections of the page, for the "On this page" bar (the ones this run has no data for are left out). */
const SECTIONS = [
  ["learned", "secnav.learned"],
  ["case", "secnav.case"],
  ["classes", "secnav.classes"],
  ["inside", "secnav.inside"],
  ["details", "secnav.details"],
] as const;

export function RunOverview() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  const { run, verdict } = detail;
  // Shared with the class section (same key): one request for both.
  const live = useLiveMs(run.id);
  const report = useQuery({ queryKey: ["classes", run.id], queryFn: () => api.classes(run.id), refetchInterval: live });
  const notes = problemNotes(detail);

  return (
    <>
      <SectionNav items={SECTIONS.map(([id, label]) => ({ id, label: t(label) }))} />
      <Page className="mx-auto flex max-w-[1280px] flex-col gap-4 pt-7 pb-16 md:px-6">
        <header id="summary" className="flex flex-col gap-3 pb-3">
          <h1 className="m-0 display text-[2.5rem] leading-[1.15] tracking-[-0.018em] [overflow-wrap:anywhere] max-sm:text-[1.875rem]">
            {runHeading(run.model, run.dataset)}
          </h1>
          <div className="flex flex-wrap items-baseline justify-between gap-x-8 gap-y-2">
            <div className="flex min-w-0 flex-col gap-1.5">
              <p className="m-0 max-w-[80ch] text-base">{verdict.headline}</p>
              {notes.length > 0 && <NoteList items={notes} className="text-ink-2" />}
            </div>
            <PredictLink runId={run.id} />
          </div>
          <dl className="m-0 flex flex-wrap gap-x-6 gap-y-1 text-ui">
            {runFacts(detail).map(([k, v]) => (
              <div key={k} className="flex gap-1.5">
                <dt className="text-ink-2">{k}</dt>
                <dd className="m-0">{v}</dd>
              </div>
            ))}
          </dl>
        </header>

        <LearningCards detail={detail} kpis={runKpis(detail, report.data)} />

        <CaseViewer runId={run.id} />

        <ClassSection runId={run.id} />

        {/* Side by side when the run has both; the details alone take the whole row. */}
        <div className="grid gap-x-12 lg:grid-cols-2 [&>:only-child]:col-span-full">
          <InsideBlock runId={run.id} hasLayers={detail.has_layers} />
          <RunDetailsSection detail={detail} />
        </div>
      </Page>
    </>
  );
}
