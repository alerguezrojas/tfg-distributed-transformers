import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { Link, useParams } from "react-router-dom";
import { EChart } from "../components/EChart";
import { LayersSection } from "../components/LayersSection";
import { Badge, Card, CardBody, CardHeader, CardTitle, toneOf } from "../components/ui/primitives";
import { ApiError, api, type RunDetail } from "../lib/api";
import { lossOption, metricOption, themeFor } from "../lib/charts";
import { useTheme } from "../lib/theme";
import { fmtDate, fmtDuration, fmtMetric } from "../lib/utils";

export function RunPage() {
  const { id = "" } = useParams();
  const { data, error, isPending } = useQuery({
    queryKey: ["run", id],
    queryFn: () => api.run(id),
    retry: (count, e) => !(e instanceof ApiError && e.status === 404) && count < 2,
  });

  if (isPending) return <p className="text-muted-foreground">Loading run...</p>;
  if (error) {
    return (
      <div className="flex flex-col gap-2">
        <p className="text-error">
          {error instanceof ApiError && error.status === 404 ? "This run does not exist." : error.message}
        </p>
        <Link to="/runs" className="text-primary hover:underline">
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

  return (
    <div className="flex flex-col gap-6">
      <div>
        <Link to="/runs" className="text-sm text-muted-foreground hover:text-foreground">
          &larr; Runs
        </Link>
        <div className="mt-2 flex flex-wrap items-center gap-3">
          <h1 className="text-xl font-semibold">{run.title}</h1>
          <Badge tone={toneOf(verdict.tone)}>{run.state_label}</Badge>
        </div>
        <p className="mt-1 text-sm">{verdict.headline}</p>
        {verdict.problems.map((p) => (
          <p key={p} className="text-sm text-warn">
            {p}
          </p>
        ))}
      </div>

      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label={`Best val ${detail.metric_name}`} value={fmtMetric(run.best_val)} />
        <Stat label={`Test ${detail.metric_name}`} value={fmtMetric(run.test)} />
        <Stat label="Duration" value={fmtDuration(run.duration_s)} />
        <Stat
          label="Epochs"
          value={run.planned_epochs ? `${run.epochs_done} / ${run.planned_epochs}` : String(run.epochs_done)}
        />
      </dl>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Loss</CardTitle>
          </CardHeader>
          <CardBody>
            <EChart option={loss} height={280} label="Training and validation loss per epoch" />
          </CardBody>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>{detail.metric_long_name}</CardTitle>
          </CardHeader>
          <CardBody>
            <EChart option={metric} height={280} label={`Validation ${detail.metric_name} per epoch`} />
          </CardBody>
        </Card>
      </div>

      {detail.has_layers ? (
        <LayersSection runId={run.id} />
      ) : (
        <Card>
          <CardHeader>
            <CardTitle>Layers</CardTitle>
          </CardHeader>
          <CardBody>
            <p className="text-muted-foreground">This run did not record layer statistics.</p>
          </CardBody>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Configuration</CardTitle>
          <p className="text-sm text-muted-foreground">
            Started {fmtDate(run.started_at)} on {run.env}
          </p>
        </CardHeader>
        <CardBody>
          {detail.command && (
            <pre className="mb-4 overflow-x-auto rounded-md bg-muted p-3 text-xs">{detail.command}</pre>
          )}
          <dl className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2">
            {detail.settings.map((s) => (
              <div key={s.name} className="flex justify-between gap-4 border-b border-border py-1">
                <dt className="text-muted-foreground">{s.name}</dt>
                <dd className="text-right tabular-nums">{s.value}</dd>
              </div>
            ))}
          </dl>
        </CardBody>
      </Card>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <Card className="px-4 py-3">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="text-xl font-semibold tabular-nums">{value}</dd>
    </Card>
  );
}
