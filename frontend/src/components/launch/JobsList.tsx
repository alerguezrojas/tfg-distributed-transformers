import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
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
  return (
    <Section title={t("launch.jobs.title")} description={t("launch.jobs.lead")}>
      {jobs.isPending && <p className="text-ink-2">{t("launch.jobs.loading")}</p>}
      {jobs.error && <p className="text-ink-2">{t("launch.jobs.error", { message: jobs.error.message })}</p>}
      {jobs.data && jobs.data.length === 0 && <p className="text-ink-2">{t("launch.jobs.none")}</p>}
      {jobs.data && jobs.data.length > 0 && (
        <div>
          <ul className="m-0 flex list-none flex-col p-0">
            {visibleRows(jobs.data, all, FOLD_AT).map((j) => (
              <li key={j.id} className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-rule-soft py-2.5 last:border-b-0">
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
          {isFolded(jobs.data.length, FOLD_AT) && <ShowAllButton expanded={all} total={jobs.data.length} onToggle={() => setAll(!all)} />}
        </div>
      )}
    </Section>
  );
}
