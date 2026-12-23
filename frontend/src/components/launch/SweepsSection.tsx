import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { api, type SweepItem, type SweepView } from "../../lib/api";
import { compareHref } from "../../lib/compare";
import { fmtDateTime } from "../../lib/format";
import { LIVE_MS } from "../../lib/live";
import { modelName } from "../../lib/names";
import { bestOf, runsOf, settled, spread } from "../../lib/sweep";
import { cn, fmtDuration, fmtMetric, NO_VALUE } from "../../lib/utils";
import { Button, Section, TD, TH } from "../ui/primitives";
import { settingName } from "./SweepStep";

const STATE: Record<string, MessageKey> = {
  waiting: "sweep.waiting", launching: "sweep.launching", removed: "sweep.removed", discarded: "sweep.discarded", interrupted: "sweep.interrupted",
  running: "launch.status.running", finished: "launch.status.finished", failed: "launch.status.failed", unknown: "launch.status.unknown",
};

/** The latest sweeps with what each value got. Not drawn until there is one. */
export function SweepsSection({ readOnly, locked }: { readOnly: boolean; locked: boolean }) {
  const t = useT();
  const sweeps = useQuery({
    queryKey: ["sweeps"],
    queryFn: api.sweeps,
    staleTime: 0,
    refetchInterval: (q) => (q.state.data?.some((s) => !settled(s.items)) ? LIVE_MS : false),
  });
  if (sweeps.error) return <p className="m-0 text-ink-2">{t("sweep.loadError", { message: sweeps.error.message })}</p>;
  if (!sweeps.data?.length) return null;
  return (
    <Section id="sweeps" title={t("sweep.title")} description={t("sweep.lead")}>
      <ul className="m-0 flex list-none flex-col gap-4 p-0">
        {sweeps.data.map((s) => (
          <Sweep key={s.id} sweep={s} why={readOnly ? "launch.queue.readOnly" : locked ? "launch.why.locked" : null} />
        ))}
      </ul>
    </Section>
  );
}

function Sweep({ sweep: s, why }: { sweep: SweepView; why: MessageKey | null }) {
  const t = useT();
  const client = useQueryClient();
  const cancel = useMutation({
    mutationFn: () => api.sweepCancel(s.id),
    onSuccess: (now) => {
      client.setQueryData(["sweeps"], now);
      void client.invalidateQueries({ queryKey: ["queue"] });
    },
  });
  const name = settingName(s.key, t);
  const config = s.config.replace(/^configs\//, "").replace(/\.ya?ml$/, "");
  const left = s.items.filter((i) => i.state === "waiting").length;
  const runs = runsOf(s.items);
  const best = s.key === "seed" ? null : bestOf(s.items);
  const seeds = s.key === "seed" ? spread(s.items) : null;
  const metric = s.items.find((i) => i.metric_name)?.metric_name;
  return (
    <li className="panel flex min-w-0 flex-col gap-3 p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
        <div className="min-w-0">
          <h3 className="m-0 text-base font-medium [overflow-wrap:anywhere]">{name}</h3>
          <p className="m-0 text-ui text-ink-2 [overflow-wrap:anywhere]">
            {[s.key === "model" ? "" : s.model ? modelName(s.model) : "", config, s.strategy, fmtDateTime(new Date(s.created * 1000))].filter(Boolean).join(", ")}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {runs.length > 1 && (
            <Link to={compareHref(runs)} className="text-ui">
              {t("sweep.compare", { n: runs.length })}
            </Link>
          )}
          {left > 0 && (
            <Button type="button" disabled={!!why || cancel.isPending} onClick={() => cancel.mutate()}>
              {left === 1 ? t("sweep.cancel.one") : t("sweep.cancel", { n: left })}
            </Button>
          )}
        </div>
      </div>
      {left > 0 && why && <p className="m-0 text-xs text-ink-2">{t(why)}</p>}
      {cancel.error && <p role="alert" className="m-0 text-ui text-critical">{t("launch.queue.actionError", { message: cancel.error.message })}</p>}
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-ui">
          <thead>
            <tr>
              <th className={cn(TH, "static bg-transparent")}>{t("sweep.value")}</th>
              <th className={cn(TH, "static bg-transparent")}>{t("sweep.state")}</th>
              <th className={cn(TH, "static bg-transparent text-right")}>{metric ? `${t("sweep.result")} (${metric})` : t("sweep.result")}</th>
              <th className={cn(TH, "static bg-transparent text-right")}>{t("sweep.duration")}</th>
              <th className={cn(TH, "static bg-transparent pr-0")}>
                <span className="sr-only">{t("sweep.openRun")}</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {s.items.map((i) => (
              <Row key={i.entry_id} item={i} best={i === best} />
            ))}
          </tbody>
        </table>
      </div>
      {seeds && <p className="m-0 text-ui">{t("sweep.seeds", { n: seeds.n, mean: fmtMetric(seeds.mean), sd: fmtMetric(seeds.sd) })}</p>}
      {best && <p className="m-0 text-xs text-ink-2">{t("sweep.once")}</p>}
    </li>
  );
}

function Row({ item: i, best }: { item: SweepItem; best: boolean }) {
  const t = useT();
  return (
    <tr className="group">
      <th scope="row" className={cn(TD, "text-left [overflow-wrap:anywhere]", best ? "font-semibold" : "font-normal")}>{i.value}</th>
      <td className={cn(TD, i.state === "finished" || i.state === "running" ? "" : "text-ink-2")}>
        {t(STATE[i.state] ?? "launch.status.unknown")}
        {i.reason && <span className="block text-xs [overflow-wrap:anywhere]">{i.reason}</span>}
      </td>
      <td className={cn(TD, "tnum text-right", best && "font-semibold")}>{fmtMetric(i.best_val)}</td>
      <td className={cn(TD, "tnum text-right whitespace-nowrap")}>{i.duration_s != null ? fmtDuration(i.duration_s) : NO_VALUE}</td>
      <td className={cn(TD, "pr-0 text-right whitespace-nowrap")}>
        {i.run_id ? <Link to={`/runs/${encodeURIComponent(i.run_id)}`}>{t("sweep.openRun")}</Link> : i.job_id ? <Link to={`/launch/jobs/${i.job_id}`}>{t("live.job")}</Link> : null}
      </td>
    </tr>
  );
}
