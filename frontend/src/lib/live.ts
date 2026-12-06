import { useQuery } from "@tanstack/react-query";
import { t } from "../i18n";
import { api, type LiveProgress } from "./api";

/** How often the pages of a run in progress ask the server again. */
export const LIVE_MS = 5000;

/** ``refetchInterval`` for a run state: every ``LIVE_MS`` while it is running, never after. */
export function liveInterval(state: string | undefined): number | false {
  return state === "running" ? LIVE_MS : false;
}

/** The ``refetchInterval`` of every query of the run ``runId``: ``LIVE_MS`` while the run is
 * running and ``false`` once it ends (the last refresh brings the final data). It shares the
 * ``["run", id]`` query of the run page, so it costs no extra request. */
export function useLiveMs(runId: string): number | false {
  const { data } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.run(runId),
    select: (d) => d.run.state,
  });
  return liveInterval(data);
}

/** Where a running run is, for the bar: "epoch 4 of 15, batch 120 of 310" (what it knows). */
export function liveText(live: LiveProgress | null | undefined): string {
  if (!live || live.epoch == null) return "";
  const parts = [
    live.epochs != null ? t("live.epochOf", { epoch: live.epoch, total: live.epochs }) : t("live.epoch", { epoch: live.epoch }),
  ];
  if (live.batch != null)
    parts.push(
      live.n_batches != null ? t("live.batchOf", { batch: live.batch, total: live.n_batches }) : t("live.batch", { batch: live.batch }),
    );
  return parts.join(", ");
}
