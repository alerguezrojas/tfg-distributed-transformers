import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useT } from "../../i18n";
import { api, runPath } from "../../lib/api";
import { fmtBytes } from "../../lib/explore";
import { fmtDateTime } from "../../lib/format";
import { useCanWrite } from "../explore/DownloadAction";
import { queryStatus } from "../inside/common";
import { Button, buttonClass, Section } from "../ui/primitives";

/** The HTML report of the run (``paravit report``): ask for it, follow it, open or download it. */
export function ReportSection({ runId }: { runId: string }) {
  const t = useT();
  const client = useQueryClient();
  const write = useCanWrite();
  const key = ["report", runId];
  const report = useQuery({
    queryKey: key,
    queryFn: () => api.report(runId),
    staleTime: 0,
    refetchInterval: (q) => (q.state.data?.state === "running" ? 1500 : false),
  });
  const start = useMutation({
    mutationFn: () => api.writeReport(runId),
    onSuccess: (data) => client.setQueryData(key, data),
  });
  const data = report.data;
  const running = data?.state === "running" || start.isPending;
  const blocked = data?.reason || (write.why && t(write.why === "readOnly" ? "report.readOnly" : "report.locked"));
  const file = runPath(runId, "report/html");

  return (
    <Section className="mt-0 border-t-0 pt-0" title={t("report.title")} description={t("report.desc")}>
      {queryStatus(report, t("report.title"))}
      {data && (
        <div className="flex flex-col gap-2 text-ui">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <Button primary={data.state !== "ready"} disabled={!write.can || !!data.reason || running} onClick={() => start.mutate()}>
              {t(data.state === "ready" ? "report.again" : "report.write")}
            </Button>
            {data.state === "ready" && !running && (
              <>
                <a href={file} target="_blank" rel="noopener noreferrer" className={buttonClass({ primary: true })}>
                  {t("report.open")}
                </a>
                <a href={`${file}?download=1`} download className={buttonClass()}>
                  {t("report.download")}
                </a>
                <span className="tnum text-ink-2">
                  {t("report.ready", { when: fmtDateTime(new Date((data.finished ?? data.started!) * 1000)), size: fmtBytes(data.size ?? 0) })}
                </span>
              </>
            )}
            {running && <span role="status" className="text-ink-2">{t("report.writing")}</span>}
          </div>
          {blocked && <p className="m-0 text-ink-2">{blocked}</p>}
          {!data.reason && !data.inspected && <p className="m-0 text-ink-2">{t("report.noMonitor")}</p>}
          {data.state === "failed" && !running && (
            <p role="alert" className="m-0 text-critical [overflow-wrap:anywhere]">{t("report.failed", { error: data.error })}</p>
          )}
          {start.error && <p role="alert" className="m-0 text-critical">{start.error.message}</p>}
        </div>
      )}
    </Section>
  );
}
