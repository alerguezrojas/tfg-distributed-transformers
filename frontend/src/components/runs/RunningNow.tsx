import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { RunRow } from "../../lib/api";
import { runHeading } from "../../lib/names";
import { runProgress, splitTitle } from "../../lib/runs";
import { fmtDuration } from "../../lib/utils";
import { Panel } from "../ui/primitives";

/** What is training now, above the list. */
export function RunningNow({ runs }: { runs: RunRow[] }) {
  const t = useT();
  return (
    <Panel className="flex flex-col gap-3 p-4" aria-labelledby="runs-live-title" role="region">
      <div className="flex items-center gap-2.5">
        <h2 id="runs-live-title" className="m-0 text-base font-semibold">
          {t("runs.live.title")}
        </h2>
        <Link to="/live" className="ml-auto text-ui">
          {t("runs.live.all")}
        </Link>
      </div>
      <ul className="m-0 flex list-none flex-col gap-4 p-0">
        {runs.map((r) => (
          <RunningRow key={r.id} run={r} />
        ))}
      </ul>
    </Panel>
  );
}

function RunningRow({ run }: { run: RunRow }) {
  const t = useT();
  const { details } = splitTitle(run.title);
  const name = runHeading(run.model, run.dataset);
  const p = runProgress(run);
  const parts = [
    p.total != null
      ? t("runs.live.epochs", { done: p.done, total: p.total })
      : p.done > 0
        ? t("runs.live.epochsSoFar", { done: p.done })
        : t("runs.live.starting"),
    p.elapsed != null ? t("runs.live.elapsed", { time: fmtDuration(p.elapsed) }) : null,
    p.estimate != null ? t("runs.live.estimate", { time: fmtDuration(p.estimate) }) : null,
  ].filter(Boolean);
  return (
    <li className="flex flex-col gap-1.5">
      <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-0.5">
        <Link to={`/runs/${run.id}`} className="font-medium text-ink [overflow-wrap:anywhere] hover:text-ink hover:underline" title={run.model || undefined}>
          {name}
        </Link>
        {details && <span className="text-ui text-ink-2">{details}</span>}
        <span className="text-ui text-ink-2">{run.env}</span>
      </div>
      {p.fraction != null && (
        <div
          role="progressbar"
          aria-label={t("runs.live.progress", { name })}
          aria-valuemin={0}
          aria-valuemax={p.total ?? undefined}
          aria-valuenow={p.done}
          className="h-1 w-full max-w-xl bg-rule"
        >
          <div className="h-full bg-ink" style={{ width: `${Math.round(p.fraction * 100)}%` }} />
        </div>
      )}
      <p className="tnum m-0 text-ui text-ink-2">{parts.join(", ")}</p>
    </li>
  );
}
