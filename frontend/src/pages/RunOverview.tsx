import { useOutletContext } from "react-router-dom";
import { Page } from "../components/Layout";
import { InsideBlock } from "../components/overview/InsideBlock";
import { KpiStrip, type Kpi } from "../components/overview/KpiStrip";
import { LearningWindow } from "../components/overview/LearningWindow";
import { NoteList, PageTitle, Section, type Tone } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";
import { splitTitle } from "../lib/runs";
import { fmtDate, fmtDuration, fmtMetric } from "../lib/utils";

/** The figures of the strip under the header. */
export function runKpis(d: RunDetail): Kpi[] {
  const { run, verdict } = d;
  const items: Kpi[] = [
    {
      label: `Best validation ${d.metric_name}`,
      value: fmtMetric(run.best_val),
      note: verdict.best_epoch != null ? `at epoch ${verdict.best_epoch}` : undefined,
    },
  ];
  if (run.test != null) items.push({ label: `Test ${d.metric_name}`, value: fmtMetric(run.test) });
  items.push({
    label: "Duration",
    value: fmtDuration(run.duration_s),
    note: run.energy_kwh != null ? `${Math.round(run.energy_kwh * 1000)} Wh of energy` : undefined,
  });
  items.push({
    label: "Epochs",
    value: run.planned_epochs ? `${run.epochs_done} of ${run.planned_epochs}` : String(run.epochs_done),
  });
  return items;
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
  const { name } = splitTitle(run.title);
  const strategy = detail.settings.find((s) => s.name === "Strategy")?.value ?? run.mode;
  const facts: [string, string][] = [
    ["Dataset", run.dataset],
    ["Strategy", strategy],
    ["Environment", run.env],
    ["Started", fmtDate(run.started_at)],
  ];
  const notes = problemNotes(detail);

  return (
    <Page className="flex flex-col gap-20 md:gap-28">
      <header className="flex flex-col items-center gap-5 pt-4 text-center md:pt-10">
        <PageTitle className="max-w-[880px] text-[clamp(32px,5.2vw,52px)] leading-[1.08]">
          {name} on {run.dataset}
        </PageTitle>
        <p className="m-0 max-w-[640px] text-xl leading-[1.45] text-ink-2">{verdict.headline}</p>
        <dl className="m-0 flex flex-wrap justify-center gap-x-7 gap-y-1 text-ui">
          {facts.map(([k, v]) => (
            <div key={k} className="flex gap-1.5">
              <dt className="text-ink-2">{k}</dt>
              <dd className="m-0">{v}</dd>
            </div>
          ))}
        </dl>
      </header>

      <KpiStrip items={runKpis(detail)} label="Results of the run" />

      <Section title="How it learned" description={`Validation ${detail.metric_name} and loss after each epoch.`}>
        <div className="flex flex-col gap-4">
          <LearningWindow detail={detail} />
          {notes.length > 0 && <NoteList items={notes} />}
        </div>
      </Section>

      <InsideBlock runId={run.id} hasLayers={detail.has_layers} />

      <Section title="Run details">
        <div className="flex flex-col gap-4">
          {detail.command && (
            <pre className="m-0 rounded-surface bg-surface px-6 py-5 text-[13px] leading-6 break-words whitespace-pre-wrap">
              {detail.command}
            </pre>
          )}
          <dl className="m-0 grid grid-cols-[repeat(auto-fit,minmax(min(100%,420px),1fr))] gap-x-14 rounded-surface bg-surface px-6 py-2 sm:px-7">
            <Row name="Run" value={run.id} />
            {detail.settings.map((s) => (
              <Row key={s.name} name={s.name} value={s.value} />
            ))}
          </dl>
        </div>
      </Section>
    </Page>
  );
}

function Row({ name, value }: { name: string; value: string }) {
  return (
    <div className="grid grid-cols-1 gap-x-4 gap-y-0.5 sm:grid-cols-[minmax(0,190px)_minmax(0,1fr)] border-b border-rule-soft py-3.5 text-[15px]">
      <dt className="text-ink-2 [overflow-wrap:anywhere]">{name}</dt>
      <dd className="m-0 [overflow-wrap:anywhere]">{value}</dd>
    </div>
  );
}
