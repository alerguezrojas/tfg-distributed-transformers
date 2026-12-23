import { useMemo, useState, type ChangeEvent } from "react";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { filterTimeline, type ConsoleState, type TimelineFilter, type TimelineItem } from "../../lib/console";
import { fmtClock } from "../../lib/training";
import { fmtDuration, fmtMetric } from "../../lib/utils";
import { Check, Level } from "../ui/primitives";

export const METRIC: Record<string, string> = { f1: "F1", f1_optimal: "F1*", auc: "AUC", qwk: "QWK" };

/** What happened in the run, newest first: epochs, alerts and, if asked, what was recorded. */
export function Timeline({ state }: { state: ConsoleState }) {
  const t = useT();
  const [filter, setFilter] = useState<TimelineFilter>({ epochs: true, alerts: true, inspect: false });
  const items = useMemo(() => filterTimeline(state.timeline, filter).slice().reverse(), [state.timeline, filter]);
  const toggle = (k: keyof TimelineFilter) => (e: ChangeEvent<HTMLInputElement>) => setFilter((f) => ({ ...f, [k]: e.target.checked }));
  const start = state.startTime;
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-x-5 gap-y-2">
        <Check label={t("console.f.epochs")} checked={filter.epochs} onChange={toggle("epochs")} />
        <Check label={t("console.f.alerts")} checked={filter.alerts} onChange={toggle("alerts")} />
        <Check label={t("console.f.inspect")} checked={filter.inspect} onChange={toggle("inspect")} />
      </div>
      {items.length === 0 ? (
        <p className="m-0 text-ui text-ink-2">{t("console.noEvents")}</p>
      ) : (
        <ol className="m-0 flex max-h-[28rem] list-none flex-col overflow-auto p-0" aria-live="polite" aria-relevant="additions">
          {items.map((it) => (
            <li key={it.key} className="grid grid-cols-[4.5rem_minmax(0,1fr)] items-baseline gap-x-2 border-b border-rule-soft py-1.5 text-ui last:border-b-0">
              <span className="text-ink-2 tabular-nums">{start != null ? fmtClock(it.time - start) : ""}</span>
              <ItemText item={it} metric={METRIC[state.header?.selectMetric ?? ""] ?? ""} />
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

/** Why the run stopped early (`reason` of the `early_stop` event); without it, the patience ran out. */
const STOP_TEXT: Record<string, MessageKey> = { time_budget: "console.ev.stopTime", energy_budget: "console.ev.stopEnergy" };

function ItemText({ item, metric }: { item: TimelineItem; metric: string }) {
  const t = useT();
  switch (item.kind) {
    case "start":
      return <span>{t("console.ev.start")}</span>;
    case "epoch":
      return (
        <span className="flex flex-wrap gap-x-4 tabular-nums">
          <span className="font-medium">{t("console.ev.epoch", { n: item.epoch ?? "-" })}</span>
          {item.value != null && metric && <span>{`${metric} ${fmtMetric(item.value)}`}</span>}
          {item.loss != null && <span className="text-ink-2">{t("console.ev.loss", { v: fmtMetric(item.loss) })}</span>}
          {item.seconds != null && <span className="text-ink-2">{fmtDuration(item.seconds)}</span>}
          {item.best && <span className="font-medium">{t("console.ev.best")}</span>}
        </span>
      );
    case "alert":
      return (
        <span>
          <Level level={item.level === "critical" ? "error" : "warn"} />
          {item.message || item.code}
          {item.epoch != null && <span className="text-ink-2"> {t("console.ev.inEpoch", { n: item.epoch })}</span>}
        </span>
      );
    case "stop":
      return <span>{t(STOP_TEXT[item.code ?? ""] ?? "console.ev.stop", { n: item.epoch ?? "-" })}</span>;
    case "end":
      return <span className="font-medium">{t(`console.final.${item.status ?? "completed"}` as MessageKey)}</span>;
    default:
      return (
        <span className="text-ink-2">
          {t("console.ev.inspect", { what: item.what ?? "" })}
          {item.epoch != null && ` ${t("console.ev.inEpoch", { n: item.epoch })}`}
        </span>
      );
  }
}
