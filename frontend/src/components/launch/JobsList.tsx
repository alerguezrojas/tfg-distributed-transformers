import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type JobRow, type RunRow } from "../../lib/api";
import { LIVE_MS } from "../../lib/live";
import { modelName, runHeading } from "../../lib/names";
import { fmtMetric } from "../../lib/utils";
import { Curve } from "../runs/Curve";
import { Section, ShowAllButton } from "../ui/primitives";
import { isFolded, visibleRows } from "../../lib/rows";
import { JobStatus, RunLink, startedText } from "./common";

/** Jobs listed before the button that shows the rest. */
const FOLD_AT = 10;

/** The jobs launched from this machine, newest first; it refreshes while any of them runs. */
export function JobsList() {
  const t = useT();
  const [all, setAll] = useState(false);
  const jobs = useQuery({
    queryKey: ["jobs"],
    queryFn: api.jobs,
    staleTime: 0,
    refetchInterval: (q) => (q.state.data?.some((j) => j.status === "running") ? 4000 : false),
  });
  // What each job trained and how it went: from its run, once it has one.
  const training = jobs.data?.some((j) => j.status === "running");
  const rows = useQuery({ queryKey: ["runs"], queryFn: api.runs, retry: false, refetchInterval: training ? LIVE_MS : false });
  // A job that starts its run or ends changes what its row says: ask for the runs once more.
  const client = useQueryClient();
  const known = jobs.data?.map((j) => `${j.id} ${j.status} ${j.run_id ?? ""}`).join();
  const before = useRef(known);
  useEffect(() => {
    if (before.current !== undefined && before.current !== known) void client.invalidateQueries({ queryKey: ["runs"] });
    before.current = known;
  }, [client, known]);
  return (
    <Section title={t("launch.jobs.title")} description={t("launch.jobs.lead")}>
      {jobs.isPending && <p className="text-ink-2">{t("launch.jobs.loading")}</p>}
      {jobs.error && <p className="text-ink-2">{t("launch.jobs.error", { message: jobs.error.message })}</p>}
      {jobs.data && jobs.data.length === 0 && <p className="text-ink-2">{t("launch.jobs.none")}</p>}
      {jobs.data && jobs.data.length > 0 && (
        <div>
          <ul className="m-0 flex list-none flex-col p-0">
            {visibleRows(jobs.data, all, FOLD_AT).map((j) => (
              <Job key={j.id} job={j} run={rows.data?.find((r) => r.id === j.run_id)} />
            ))}
          </ul>
          {isFolded(jobs.data.length, FOLD_AT) && <ShowAllButton expanded={all} total={jobs.data.length} onToggle={() => setAll(!all)} />}
        </div>
      )}
    </Section>
  );
}

function Job({ job: j, run }: { job: JobRow; run?: RunRow }) {
  const config = j.config.replace(/^configs\//, "").replace(/\.ya?ml$/, "");
  return (
    <li className="flex flex-wrap items-center gap-x-6 gap-y-2 border-b border-rule-soft py-3 last:border-b-0">
      <span className="min-w-0 flex-1 basis-60">
        <Link to={`/launch/jobs/${j.id}`} className="font-medium text-ink [overflow-wrap:anywhere] hover:text-ink hover:underline" title={j.id}>
          {run ? runHeading(run.model, run.dataset) : j.model ? modelName(j.model) : config}
        </Link>
        <span className="block truncate text-xs text-ink-2" title={j.command_short}>
          {[config, j.strategy, startedText(j), j.gpus.length ? `GPU ${j.gpus.join(", ")}` : ""].filter(Boolean).join(", ")}
        </span>
      </span>
      {j.status !== "finished" && <JobStatus status={j.status} />}
      {run && (
        <span className="flex items-center gap-4 max-sm:hidden">
          <Curve values={run.curve ?? []} />
          <span className="tnum w-24 text-right text-ui">
            <span className="mr-1.5 text-ink-2">{run.metric_name}</span>
            {fmtMetric(run.best_val)}
          </span>
        </span>
      )}
      <RunLink job={j} className="text-ui" />
    </li>
  );
}
