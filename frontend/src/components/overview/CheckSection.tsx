import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type RunCheckView } from "../../lib/api";
import { checkBars, checkLabel, checkSummary, fmtCheck } from "../../lib/check";
import { useLiveMs } from "../../lib/live";
import { fmtError } from "../../lib/predictor";
import { NO_VALUE, cn } from "../../lib/utils";
import { Section, TD, TH, buttonClass } from "../ui/primitives";

/** The run against what was expected of it: what the predictor says of its setup, what a benchmark
 * of the same setup measured and what the training did, quantity by quantity. */
export function CheckSection({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["run-check", runId], queryFn: () => api.runCheck(runId), refetchInterval: live });
  const check = q.data;
  if (!check && !q.error) return null;
  return (
    <Section id="check" title={t("check.title")} description={check?.available ? t("check.note") : undefined}>
      {q.error && <p role="alert" className="m-0 text-ui text-critical">{q.error.message}</p>}
      {check && (check.available ? <Body check={check} /> : <p className="m-0 max-w-[80ch] text-ui text-ink-2">{check.reason}</p>)}
      {check && <Benchmark check={check} runId={runId} />}
    </Section>
  );
}

function Body({ check }: { check: RunCheckView }) {
  const t = useT();
  const bars = checkBars(check);
  const withBench = check.rows.some((r) => r.benchmark != null);
  const withPrediction = check.rows.some((r) => r.predicted != null);
  const notes = [...(check.no_prediction ? [t("check.noPrediction", { reason: check.no_prediction })] : []), ...check.prediction_notes, ...check.run_notes];
  return (
    <div className="flex flex-col gap-6">
      <div className="flex max-w-[80ch] flex-col gap-1">
        <p className="m-0">{checkSummary(check)}</p>
        <p className="m-0 text-ui text-ink-2">{check.setup}</p>
      </div>
      {bars.length > 1 && (
        <dl aria-label={t("check.bars")} className="m-0 grid max-w-[760px] grid-cols-[max-content_minmax(0,1fr)] items-center gap-x-4 gap-y-2 text-ui">
          {bars.map((b) => (
            <div key={b.key} className="contents">
              <dt className={cn(b.key === "measured" ? "font-medium" : "text-ink-2")}>{t(`check.col.${b.key}`)}</dt>
              <dd className="m-0 flex items-center gap-3">
                <span aria-hidden className={cn("h-3 shrink-0", b.key === "measured" ? "bg-ink" : b.key === "predicted" ? "bg-accent" : "bg-accent/45")} style={{ width: `${b.share * 70}%` }} />
                <span className="whitespace-nowrap tabular-nums">{b.text}</span>
              </dd>
            </div>
          ))}
        </dl>
      )}
      <div className="max-w-[760px] overflow-x-auto">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <caption className="sr-only">{t("check.caption")}</caption>
          <thead>
            <tr>
              <th scope="col" className={cn(TH, "pl-0")}>{t("check.col.what")}</th>
              {withPrediction && <th scope="col" className={cn(TH, "text-right")}>{t("check.col.predicted")}</th>}
              {withBench && <th scope="col" className={cn(TH, "text-right")}>{t("check.col.benchmark")}</th>}
              <th scope="col" className={cn(TH, "pr-0 text-right")}>{t("check.col.measured")}</th>
            </tr>
          </thead>
          <tbody>
            {check.rows.map((r) => (
              <tr key={r.key} className="group hover:bg-surface-2">
                <th scope="row" className={cn(TD, "pl-0 text-left font-normal")}>{checkLabel(r.key)}</th>
                {withPrediction && <Expected value={r.predicted} error={r.predicted_error_pct} k={r.key} />}
                {withBench && <Expected value={r.benchmark} error={r.benchmark_error_pct} k={r.key} />}
                <td className={cn(TD, "pr-0 text-right font-medium whitespace-nowrap tabular-nums")}>{fmtCheck(r.key, r.measured)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {notes.length > 0 && (
        <ul className="m-0 flex max-w-[80ch] list-none flex-col gap-1 p-0 text-ui text-ink-2">
          {notes.map((n) => (
            <li key={n} className="first-letter:uppercase">
              {n}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** An expected value with how far it was from the run, or a dash. */
function Expected({ value, error, k }: { value?: number | null; error?: number | null; k: string }) {
  return (
    <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>
      {value == null ? NO_VALUE : fmtCheck(k, value)}
      {error != null && <span className="inline-block min-w-14 pl-3 text-ink-2">{fmtError(error)}</span>}
    </td>
  );
}

/** Where the benchmark comes from, or why there is none and how to get it. */
function Benchmark({ check, runId }: { check: RunCheckView; runId: string }) {
  const t = useT();
  const options = useQuery({ queryKey: ["launch-options"], queryFn: api.launchOptions, staleTime: 10_000, enabled: check.can_measure && !check.benchmark_id });
  if (check.benchmark_id) {
    return (
      <p className="m-0 max-w-[80ch] text-ui text-ink-2">
        {check.benchmark_notes.map((n) => `${n} `)}
        <Link to={`/predictor?view=benchmark&bench=${encodeURIComponent(check.benchmark_id)}`} className="text-accent">
          {t("check.openReport")}
        </Link>
      </p>
    );
  }
  if (!check.no_benchmark || !check.available) return null;
  // Only a GPU like the run's gives a comparable figure: elsewhere the button would mislead.
  const here = !!check.gpu && !!options.data?.gpus.some((g) => g.name.includes(check.gpu!));
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-ui">
      <p className="m-0 text-ink-2">{t("check.noBenchmark", { reason: check.no_benchmark })}</p>
      {check.can_measure && here && (
        <Link to={`/predictor?view=benchmark&measure=${encodeURIComponent(runId)}`} className={buttonClass()}>
          {t("check.measure")}
        </Link>
      )}
    </div>
  );
}
