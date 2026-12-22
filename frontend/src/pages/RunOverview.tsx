import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../lib/live";
import { Link, useOutletContext } from "react-router-dom";
import { Page } from "../components/Layout";
import { t, useT } from "../i18n";
import { CaseViewer } from "../components/overview/CaseViewer";
import { ClassSection } from "../components/overview/ClassSection";
import { InsideBlock } from "../components/overview/InsideBlock";
import { KpiStrip, type Kpi } from "../components/overview/KpiStrip";
import { LearningWindow } from "../components/overview/LearningWindow";
import { PredictLink } from "../components/predictor/PredictLink";
import { RunDetailsSection } from "../components/overview/RunDetailsSection";
import { NoteList, Section, type Tone } from "../components/ui/primitives";
import { SectionNav } from "../components/ui/SectionNav";
import { api, type ClassReport, type RunDetail } from "../lib/api";
import { fmtEnergy } from "../lib/details";
import { runHeading } from "../lib/names";
import { kpiBand } from "../lib/overview";
import { fmtDate, fmtDuration, fmtMetric } from "../lib/utils";

/** The figures of the band under the header (see ``kpiBand``), as strip items. */
export function runKpis(d: RunDetail, report?: ClassReport | null): Kpi[] {
  return kpiBand(d, report).map((k) => ({
    label: k.label,
    value: k.value,
    note: k.note,
    delta: k.delta,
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
  ["summary", "secnav.summary"],
  ["case", "secnav.case"],
  ["learned", "secnav.learned"],
  ["inside", "secnav.inside"],
  ["classes", "secnav.classes"],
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
      <Page className="flex flex-col gap-4">
        <header id="summary" className="flex flex-wrap items-start justify-between gap-x-8 gap-y-2">
          <div className="flex min-w-0 flex-col gap-1">
          {/* The run bar above already shows the name in sight; the heading stays for screen readers. */}
          <h1 className="sr-only">{runHeading(run.model, run.dataset)}</h1>
          <p className="m-0 max-w-[90ch] text-base font-medium">{verdict.headline}</p>
          <dl className="m-0 flex flex-wrap gap-x-5 gap-y-0.5 text-ui">
            {runFacts(detail).map(([k, v]) => (
              <div key={k} className="flex gap-1.5">
                <dt className="text-ink-2">{k}</dt>
                <dd className="m-0">{v}</dd>
              </div>
            ))}
          </dl>
          </div>
          <PredictLink runId={run.id} />
        </header>

        <KpiStrip items={runKpis(detail, report.data)} label={t("overview.results")} />

        <CaseViewer runId={run.id} />

        <Section
          id="learned"
          title={t("overview.learned")}
          description={t("overview.learnedDesc", { metric: detail.metric_name })}
          actions={detail.curves.length > 1 ? <Link to={`/runs/${run.id}/training?view=replay`} className="text-ui">{t("replay.open")}</Link> : undefined}
        >
          <div className="flex flex-col gap-4">
            <LearningWindow detail={detail} />
            {notes.length > 0 && <NoteList items={notes} />}
          </div>
        </Section>

        <InsideBlock runId={run.id} hasLayers={detail.has_layers} />

        <ClassSection runId={run.id} />

        <RunDetailsSection detail={detail} />
      </Page>
    </>
  );
}
