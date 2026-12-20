import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { CommandBox, JobStatus, RelaunchLink, RunLink, startedText } from "../components/launch/common";
import { Button, PageTitle, Panel } from "../components/ui/primitives";
import { useT } from "../i18n";
import { ApiError, api } from "../lib/api";
import { jobInterval } from "../lib/launch";

/** One job: its state as it changes, the tail of its output, the link to its run and Stop. */
export function LaunchJobPage() {
  const t = useT();
  const { id = "" } = useParams();
  const client = useQueryClient();
  const [asking, setAsking] = useState(false);
  const job = useQuery({
    queryKey: ["job", id],
    queryFn: () => api.job(id),
    staleTime: 0,
    retry: false,
    refetchInterval: (q) => jobInterval(q.state.data?.status, q.state.data?.started, Date.now()),
  });
  const options = useQuery({ queryKey: ["launch-options"], queryFn: api.launchOptions, staleTime: 10_000 });
  const stop = useMutation({
    mutationFn: () => api.stopJob(id),
    onSuccess: (d) => {
      client.setQueryData(["job", id], d);
      void client.invalidateQueries({ queryKey: ["jobs"] });
      setAsking(false);
    },
  });
  const readOnly = options.data?.read_only ?? false;
  const locked = !readOnly && (options.data?.write_locked ?? false);
  const j = job.data;
  const missing = job.error instanceof ApiError && job.error.status === 404;

  return (
    <Page className="flex flex-col gap-8">
      <nav aria-label={t("launch.breadcrumb")}>
        <Link to="/launch" className="text-ui">
          {t("launch.back")}
        </Link>
      </nav>
      {job.isPending && <p className="text-ink-2">{t("launch.job.loading")}</p>}
      {missing && <Notice>{t("launch.job.missing", { id })}</Notice>}
      {job.error && !missing && <Notice>{t("launch.job.error", { message: job.error.message })}</Notice>}
      {j && (
        <>
          <header className="flex flex-col gap-1.5">
            <PageTitle>{t("launch.job.title")}</PageTitle>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              <JobStatus status={j.status} />
              <span className="text-ui text-ink-2 [overflow-wrap:anywhere]">
                {j.id}, {t("launch.job.started", { when: startedText(j) })}
                {j.gpus.length > 0 ? `, GPU ${j.gpus.join(", ")}` : ""}
                {j.exit_code != null && j.status === "failed" ? `, ${t("launch.job.exit", { code: j.exit_code })}` : ""}
              </span>
            </div>
            <p className="m-0 flex flex-wrap items-center gap-x-5 gap-y-2 text-base">
              <RunLink job={j} />
              <RelaunchLink kind="job" id={j.id} />
            </p>
          </header>

          {j.status === "running" && (
            <Panel className="flex flex-col gap-3 px-6 py-5">
              {readOnly || locked ? (
                <p className="m-0 text-ui text-ink-2">{readOnly ? t("launch.job.readOnlyStop") : t("launch.why.locked")}</p>
              ) : asking ? (
                <div role="alertdialog" aria-label={t("launch.stop.title")} className="flex flex-col gap-3">
                  <p className="m-0 text-ui">{t("launch.stop.confirm")}</p>
                  <div className="flex flex-wrap gap-2">
                    <Button primary type="button" disabled={stop.isPending} onClick={() => stop.mutate()}>
                      {stop.isPending ? t("launch.stop.stopping") : t("launch.stop.now")}
                    </Button>
                    <Button type="button" disabled={stop.isPending} onClick={() => setAsking(false)}>
                      {t("launch.stop.keep")}
                    </Button>
                  </div>
                </div>
              ) : (
                <div>
                  <Button type="button" onClick={() => setAsking(true)}>
                    {t("launch.stop.title")}
                  </Button>
                </div>
              )}
              {stop.error && <p role="alert" className="m-0 text-ui text-critical">{t("launch.stop.error", { message: stop.error.message })}</p>}
            </Panel>
          )}

          <section className="flex max-w-3xl flex-col gap-3">
            <h2 className="m-0 text-xl font-semibold tracking-[-0.005em]">{t("launch.command")}</h2>
            <CommandBox text={j.command_text} />
          </section>

          <section className="flex flex-col gap-3">
            <h2 className="m-0 text-xl font-semibold tracking-[-0.005em]">{t("launch.job.output")}</h2>
            {j.tail_truncated && <p className="m-0 text-xs text-ink-2">{t("launch.job.truncated")}</p>}
            <pre
              tabIndex={0}
              aria-label={t("launch.job.output")}
              className="m-0 max-h-[480px] overflow-auto rounded-[2px] bg-surface px-5 py-4 font-mono text-xs leading-5 break-words whitespace-pre-wrap"
            >
              {j.tail || t("launch.job.noOutput")}
            </pre>
          </section>
        </>
      )}
    </Page>
  );
}
