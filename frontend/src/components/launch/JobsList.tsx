import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { Panel } from "../ui/primitives";
import { JobStatus, RunLink, startedText } from "./common";

/** The jobs launched from this machine, newest first; it refreshes while any of them runs. */
export function JobsList() {
  const t = useT();
  const jobs = useQuery({
    queryKey: ["jobs"],
    queryFn: api.jobs,
    staleTime: 0,
    refetchInterval: (q) => (q.state.data?.some((j) => j.status === "running") ? 4000 : false),
  });
  return (
    <section aria-labelledby="jobs-title" className="flex flex-col gap-3 border-t border-ink pt-3.5">
      <h2 id="jobs-title" className="m-0 text-xl font-semibold tracking-[-0.005em]">
        {t("launch.jobs.title")}
      </h2>
      {jobs.isPending && <p className="text-ink-2">{t("launch.jobs.loading")}</p>}
      {jobs.error && <p className="text-ink-2">{t("launch.jobs.error", { message: jobs.error.message })}</p>}
      {jobs.data && jobs.data.length === 0 && <p className="text-ink-2">{t("launch.jobs.none")}</p>}
      {jobs.data && jobs.data.length > 0 && (
        <Panel>
          <ul className="m-0 flex list-none flex-col p-0">
            {jobs.data.map((j) => (
              <li key={j.id} className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-rule-soft px-6 py-4 last:border-b-0">
                <JobStatus status={j.status} />
                <span className="min-w-0 flex-1 basis-60">
                  <Link to={`/launch/jobs/${j.id}`} className="font-medium [overflow-wrap:anywhere]">
                    {j.id}
                  </Link>
                  <span className="block truncate text-xs text-ink-2" title={j.command_short}>
                    {j.command_short}
                  </span>
                </span>
                <span className="text-ui text-ink-2">
                  {startedText(j)}
                  {j.gpus.length > 0 ? `, GPU ${j.gpus.join(", ")}` : ""}
                </span>
                <RunLink job={j} className="text-ui" />
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </section>
  );
}
