import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { Link, useParams } from "react-router-dom";
import { ChartPanel } from "../components/ChartPanel";
import { EChart } from "../components/EChart";
import { InsideSection } from "../components/InsideSection";
import { EmptyState, LevelList, Panel, Section, Status, toneOf } from "../components/ui/primitives";
import { ApiError, api, type RunDetail } from "../lib/api";
import { curveRows, lossOption, metricOption, themeFor } from "../lib/charts";
import { splitTitle } from "../lib/runs";
import { useTheme } from "../lib/theme";
import { cn, fmtDate, fmtDuration, fmtMetric } from "../lib/utils";

export function RunPage() {
  const { id = "" } = useParams();
  const { data, error, isPending } = useQuery({
    queryKey: ["run", id],
    queryFn: () => api.run(id),
    retry: (count, e) => !(e instanceof ApiError && e.status === 404) && count < 2,
  });

  if (isPending) return <p className="text-ink-2">Loading run...</p>;
  if (error) {
    return (
      <div className="flex flex-col gap-3">
        <EmptyState>
          {error instanceof ApiError && error.status === 404 ? "This run does not exist." : error.message}
        </EmptyState>
        <Link to="/runs" className="w-fit text-accent hover:underline">
          Back to runs
        </Link>
      </div>
    );
  }
  return <RunView detail={data} />;
}

function RunView({ detail }: { detail: RunDetail }) {
  const { run, verdict } = detail;
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const loss = useMemo(() => lossOption(detail, theme), [detail, theme]);
  const metric = useMemo(() => metricOption(detail, theme), [detail, theme]);
  const { name } = splitTitle(run.title);
  const strategy = detail.settings.find((s) => s.name === "Strategy")?.value ?? run.mode;
  const meta = [run.dataset, strategy, run.env, `started ${fmtDate(run.started_at)}`];
  // Serious problems get the warning icon (critical if the run failed); the rest are notes.
  const problems = verdict.problems.map((text, i) => ({
    level: verdict.problem_levels[i] !== "serious" ? ("info" as const) : verdict.tone === "error" ? ("error" as const) : ("warn" as const),
    text,
  }));

  return (
    <div className="flex flex-col gap-8">
      <div className="flex flex-col gap-3">
        <nav aria-label="Breadcrumb" className="text-ui text-ink-2">
          <Link to="/runs" className="hover:text-accent hover:underline">
            Runs
          </Link>
          <span aria-hidden className="mx-1.5 text-ink-3">
            /
          </span>
          <span aria-current="page">{name}</span>
        </nav>
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
          <h1 className="min-w-0 text-xl font-semibold">
            {run.title}
            <span className="ml-3 font-mono text-ui font-normal text-ink-3">{run.id}</span>
          </h1>
          <Status tone={toneOf(verdict.tone)} className="text-ui">
            {run.state_label}
          </Status>
        </div>
        <p className="text-ui text-ink-2">{meta.join(" · ")}</p>
        <p className="max-w-4xl text-[15px] leading-6">{verdict.headline}</p>
        {problems.length > 0 && <LevelList items={problems} />}
      </div>

      <dl className="m-0 grid grid-cols-2 border-y border-rule md:grid-cols-4">
        <Kpi label={`Best val ${detail.metric_name}`} value={fmtMetric(run.best_val)} />
        <Kpi label={`Test ${detail.metric_name}`} value={fmtMetric(run.test)} />
        <Kpi label="Duration" value={fmtDuration(run.duration_s)} />
        <Kpi
          label="Epochs"
          value={run.planned_epochs ? `${run.epochs_done} / ${run.planned_epochs}` : String(run.epochs_done)}
        />
      </dl>

      <Section title="Training curves" description="Loss and the validation metric after each epoch.">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
          <ChartPanel title="Loss" table={curveRows(detail, "loss")}>
            <EChart option={loss} height={300} label="Training and validation loss per epoch" />
          </ChartPanel>
          <ChartPanel title={detail.metric_long_name} table={curveRows(detail, "metric")}>
            <EChart option={metric} height={300} label={`Validation ${detail.metric_name} per epoch`} />
          </ChartPanel>
        </div>
        <p className="max-w-4xl text-ui text-ink-2">
          How to read it. Grey is training, blue validation; the thin vertical line marks the best epoch. A widening
          gap between the two losses means the model is starting to memorise.
        </p>
      </Section>

      <InsideSection runId={run.id} hasLayers={detail.has_layers} />

      <Section title="Configuration" description={`Started ${fmtDate(run.started_at)} on ${run.env}.`}>
        <Panel className="flex flex-col">
          {detail.command && (
            <pre className="m-0 overflow-x-auto border-b border-rule bg-surface-2 px-4 py-3 text-xs">{detail.command}</pre>
          )}
          <dl className="m-0 grid px-4 py-1 sm:grid-cols-2 sm:gap-x-8">
            {detail.settings.map((s) => (
              <div key={s.name} className="flex justify-between gap-4 border-b border-rule py-1.5">
                <dt className="font-mono text-xs break-all text-ink-2">{s.name}</dt>
                <dd className="m-0 text-right font-mono text-xs break-all">{s.value}</dd>
              </div>
            ))}
          </dl>
        </Panel>
      </Section>
    </div>
  );
}

/** One figure of the strip under the header: no card, only a rule between neighbours. */
function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className={cn("border-rule px-4 py-3 max-md:nth-[2n]:border-l max-md:nth-[n+3]:border-t max-md:nth-[odd]:pl-0 md:not-first:border-l md:first:pl-0")}>
      <dt className="label text-ink-2">{label}</dt>
      <dd className="m-0 text-2xl font-medium">{value}</dd>
    </div>
  );
}
