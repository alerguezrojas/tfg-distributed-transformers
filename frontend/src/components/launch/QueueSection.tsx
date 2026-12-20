import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, X } from "lucide-react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type QueueDone, type QueueItem, type QueueView } from "../../lib/api";
import { fmtDateTime } from "../../lib/format";
import { Button, Panel, StatePill } from "../ui/primitives";

const WORKER_TONE = { running: "info", paused: "warn", stopped: "neutral" } as const;

/** The queue of trainings: those waiting (move, remove), the worker's state with pause and resume
 * and the last ones taken, each linking to its job or giving the reason it was not launched. */
export function QueueSection({ readOnly, locked }: { readOnly: boolean; locked: boolean }) {
  const t = useT();
  const client = useQueryClient();
  const queue = useQuery({
    queryKey: ["queue"],
    queryFn: api.queue,
    staleTime: 0,
    refetchInterval: (q) => (q.state.data && (q.state.data.pending.length > 0 || q.state.data.worker === "running") ? 4000 : false),
  });
  const change = useMutation({
    mutationFn: (run: () => Promise<QueueView>) => run(),
    onSuccess: (view) => {
      client.setQueryData(["queue"], view);
      void client.invalidateQueries({ queryKey: ["jobs"] });
    },
  });
  const frozen = readOnly || locked || change.isPending;
  const q = queue.data;
  // A queue with entries and no worker (it died, or the server did before starting it) restarts the
  // same way a paused one does: the server's resume starts a worker.
  const idle = q != null && (q.worker === "paused" || (q.worker === "stopped" && q.pending.length > 0));
  return (
    <section aria-labelledby="queue-title" className="flex flex-col gap-3 border-t border-ink pt-3.5">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <h2 id="queue-title" className="m-0 text-xl font-semibold tracking-[-0.005em]">
          {t("launch.queue.title")}
        </h2>
        {q && <StatePill tone={WORKER_TONE[q.worker]}>{t(`launch.queue.worker.${q.worker}`)}</StatePill>}
        {q && !readOnly && !locked && idle && (
          <Button type="button" disabled={frozen} onClick={() => change.mutate(api.queueResume)}>
            {t("launch.queue.resume")}
          </Button>
        )}
        {q && !readOnly && !locked && !idle && (
          <Button type="button" disabled={frozen} onClick={() => change.mutate(api.queuePause)}>
            {t("launch.queue.pause")}
          </Button>
        )}
      </div>
      <p className="m-0 max-w-3xl text-ui text-ink-2">{t("launch.queue.lead")}</p>
      {readOnly && <p className="m-0 text-ui text-ink-2">{t("launch.queue.readOnly")}</p>}
      {queue.isPending && <p className="text-ink-2">{t("launch.queue.loading")}</p>}
      {queue.error && <p className="text-ink-2">{t("launch.queue.loadError", { message: queue.error.message })}</p>}
      {change.error && <p role="alert" className="m-0 text-ui text-critical">{t("launch.queue.actionError", { message: change.error.message })}</p>}
      {q?.worker === "paused" && <p className="m-0 text-ui">{t("launch.queue.pausedNote")}</p>}
      {q && q.worker === "stopped" && q.pending.length > 0 && <p className="m-0 text-ui">{t("launch.queue.stoppedNote")}</p>}
      {q && q.pending.length === 0 && <p className="m-0 text-ink-2">{t("launch.queue.empty")}</p>}
      {q && q.pending.length > 0 && (
        <Panel>
          <ol aria-label={t("launch.queue.pending")} className="m-0 flex list-none flex-col p-0">
            {q.pending.map((item) => (
              <Pending key={item.id} item={item} last={q.pending.length} frozen={frozen} act={(run) => change.mutate(run)} />
            ))}
          </ol>
        </Panel>
      )}
      {q && q.done.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <h3 className="m-0 text-ui font-medium">{t("launch.queue.history")}</h3>
          <ul className="m-0 flex list-none flex-col p-0">
            {q.done.map((d) => (
              <Taken key={d.id} item={d} />
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}

function Pending({ item, last, frozen, act }: { item: QueueItem; last: number; frozen: boolean; act: (run: () => Promise<QueueView>) => void }) {
  const t = useT();
  return (
    <li className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-rule-soft px-6 py-3 last:border-b-0">
      <span className="w-6 text-ui tabular-nums text-ink-2">{t("launch.queue.position", { n: item.position })}</span>
      <span className="min-w-0 flex-1 basis-60">
        <span className="font-medium [overflow-wrap:anywhere]">{item.id}</span>
        <span className="block truncate text-xs text-ink-2" title={item.command_short}>
          {item.command_short}
        </span>
        <span className="block text-xs text-ink-2">
          {t("launch.queue.by", { user: item.user, when: fmtDateTime(new Date(item.queued * 1000)) })}
          {item.gpus.length > 0 ? `, GPU ${item.gpus.join(", ")}` : ""}
        </span>
      </span>
      <span className="flex gap-1.5">
        <Button type="button" disabled={frozen || item.position === 1} aria-label={t("launch.queue.upOf", { id: item.id })} title={t("launch.queue.up")} onClick={() => act(() => api.queueMove(item.id, "up"))}>
          <ArrowUp aria-hidden size={14} strokeWidth={1.8} />
        </Button>
        <Button type="button" disabled={frozen || item.position === last} aria-label={t("launch.queue.downOf", { id: item.id })} title={t("launch.queue.down")} onClick={() => act(() => api.queueMove(item.id, "down"))}>
          <ArrowDown aria-hidden size={14} strokeWidth={1.8} />
        </Button>
        <Button type="button" disabled={frozen} aria-label={t("launch.queue.removeOf", { id: item.id })} title={t("launch.queue.remove")} onClick={() => act(() => api.queueRemove(item.id))}>
          <X aria-hidden size={14} strokeWidth={1.8} />
          {t("launch.queue.remove")}
        </Button>
      </span>
    </li>
  );
}

function Taken({ item }: { item: QueueDone }) {
  const t = useT();
  return (
    <li className="flex flex-wrap items-baseline gap-x-4 gap-y-1 border-b border-rule-soft py-2 text-ui last:border-b-0">
      <span className="font-medium">{item.id}</span>
      <span className="min-w-0 text-ink-2 [overflow-wrap:anywhere]">{item.command_short}</span>
      <span className="ml-auto">
        {item.state === "launched" && item.job_id ? (
          <>
            {t("launch.queue.launched")}{" "}
            <Link to={`/launch/jobs/${item.job_id}`} className="[overflow-wrap:anywhere]">
              {item.job_id}
            </Link>
          </>
        ) : item.state === "launching" ? (
          <span className="text-ink-2">{t("launch.queue.launching")}</span>
        ) : (
          <span className="text-ink-2">{t(item.state === "interrupted" ? "launch.queue.interrupted" : "launch.queue.discarded", { reason: item.reason ?? "" })}</span>
        )}
      </span>
    </li>
  );
}
