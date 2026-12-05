import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../lib/live";
import { useOutletContext } from "react-router-dom";
import { Page } from "../components/Layout";
import { CaseViewer } from "../components/overview/CaseViewer";
import { ClassSection } from "../components/overview/ClassSection";
import { InsideBlock } from "../components/overview/InsideBlock";
import { KpiStrip, type Kpi } from "../components/overview/KpiStrip";
import { LearningWindow } from "../components/overview/LearningWindow";
import { PredictLink } from "../components/predictor/PredictLink";
import { RunDetailsSection } from "../components/overview/RunDetailsSection";
import { NoteList, PageTitle, Section, type Tone } from "../components/ui/primitives";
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
    ["Started", fmtDate(run.started_at)],
    ["Environment", run.env],
    ["Strategy", strategy],
    ["Epochs", run.planned_epochs ? `${run.epochs_done} of ${run.planned_epochs}` : String(run.epochs_done)],
  ];
  if (run.duration_s != null) facts.push(["Duration", fmtDuration(run.duration_s)]);
  if (run.energy_kwh != null) facts.push(["GPU energy", fmtEnergy(run.energy_kwh)]);
  if (run.test != null) facts.push([`Test ${d.metric_name}`, fmtMetric(run.test)]);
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

export function RunOverview() {
  const detail = useOutletContext<RunDetail>();
  const { run, verdict } = detail;
  // Shared with the class section (same key): one request for both.
  const live = useLiveMs(run.id);
  const report = useQuery({ queryKey: ["classes", run.id], queryFn: () => api.classes(run.id), refetchInterval: live });
  const notes = problemNotes(detail);

  return (
    <Page className="flex flex-col gap-20 md:gap-28">
      <header className="flex flex-col items-center gap-5 pt-4 text-center md:pt-10">
        <PageTitle className="max-w-[880px] text-[clamp(32px,5.2vw,52px)] leading-[1.08]">
          {runHeading(run.model, run.dataset)}
        </PageTitle>
        <p className="m-0 max-w-[640px] text-xl leading-[1.45] text-ink-2">{verdict.headline}</p>
        <dl className="m-0 flex flex-wrap justify-center gap-x-7 gap-y-1 text-ui">
          {runFacts(detail).map(([k, v]) => (
            <div key={k} className="flex gap-1.5">
              <dt className="text-ink-2">{k}</dt>
              <dd className="m-0">{v}</dd>
            </div>
          ))}
        </dl>
        <PredictLink runId={run.id} />
      </header>

      <KpiStrip items={runKpis(detail, report.data)} label="Results of the run" />

      <CaseViewer runId={run.id} />

      <Section title="How it learned" description={`Validation ${detail.metric_name} and loss after each epoch.`}>
        <div className="flex flex-col gap-4">
          <LearningWindow detail={detail} />
          {notes.length > 0 && <NoteList items={notes} />}
        </div>
      </Section>

      <InsideBlock runId={run.id} hasLayers={detail.has_layers} />

      <ClassSection runId={run.id} />

      <RunDetailsSection detail={detail} />
    </Page>
  );
}
