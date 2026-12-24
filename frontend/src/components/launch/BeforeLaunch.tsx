import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { CheckResponse, EstimateView } from "../../lib/api";
import { fmtInt } from "../../lib/format";
import { fmtDuration } from "../../lib/utils";
import { Button, Fold, Panel } from "../ui/primitives";
import { CheckRow, CommandBox } from "./common";
import { CostOfRecording } from "./CostOfRecording";

function Figure({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-ink-2">{label}</dt>
      <dd className="m-0 text-xl leading-tight font-semibold tabular-nums">{value}</dd>
      {sub && <dd className="m-0 text-xs text-ink-2">{sub}</dd>}
    </div>
  );
}

function Estimate({ e, epochs }: { e: EstimateView; epochs: number | null }) {
  const t = useT();
  if (e.skipped) return <p className="m-0 text-ui text-ink-2">{t("launch.noEstimate", { reason: e.skipped })}</p>;
  const memory = e.free_gb != null ? t("launch.memFree", { need: fmtInt(e.vram_gb, 1), free: fmtInt(e.free_gb, 1) }) : t("launch.memCap", { need: fmtInt(e.vram_gb, 1), cap: fmtInt(e.capacity_gb) });
  return (
    <div className="flex flex-col gap-3">
      <dl className="m-0 grid grid-cols-2 gap-x-4 gap-y-3">
        <Figure label={t("launch.est.epoch")} value={fmtDuration(e.epoch_s)} />
        <Figure label={epochs ? t("launch.est.totalN", { n: fmtInt(epochs) }) : t("launch.est.total")} value={fmtDuration(e.total_s)} sub={e.total_range_s ? t("launch.est.range", { low: fmtDuration(e.total_range_s[0]), high: fmtDuration(e.total_range_s[1]) }) : undefined} />
        <Figure label={t("launch.est.memory")} value={memory} sub={e.fits ? t("launch.est.fits") : t("launch.est.noFit")} />
        <Figure label={t("launch.est.energy")} value={`${fmtInt(e.energy_wh)} Wh`} />
      </dl>
      <p className="m-0 text-xs text-ink-2">
        {t("launch.est.basis", { gpu: e.gpu, n: e.n_gpus, images: e.n_train != null ? fmtInt(e.n_train) : "-", source: e.size_source })}{" "}
        {t("launch.est.error", { time: e.time_error, memory: e.memory_error })}{" "}
        {e.calibrated ? "" : t("launch.est.notFitted", { basis: e.basis })}
      </p>
      {e.advice && <p className="m-0 text-ui">{e.advice}</p>}
      {e.notes.length > 0 && (
        <Fold summary={t("launch.est.notes")} className="text-xs">
          <ul className="m-0 flex list-disc flex-col gap-1 pl-5 text-ink-2">
            {e.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </Fold>
      )}
    </div>
  );
}

interface Props {
  check: CheckResponse | undefined;
  error: string | null;
  stale: boolean;
  invalid: boolean;
  readOnly: boolean;
  locked: boolean;
  epochs: number | null;
  /** Which action waits for the confirmation of the warnings, if any. */
  confirming: "launch" | "queue" | null;
  launching: boolean;
  launchError: string | null;
  onLaunch: () => void;
  onCancel: () => void;
  /** Adding to the queue: the same checks, but a job already running on the GPUs is no obstacle. */
  onQueue: () => void;
  queuing: boolean;
  queueError: string | null;
  queued: string | null;
}

/** The right column: what the predictor says, the checks, the exact command and the button. */
export function BeforeLaunch({ check, error, stale, invalid, readOnly, locked, epochs, confirming, launching, launchError, onLaunch, onCancel, onQueue, queuing, queueError, queued }: Props) {
  const t = useT();
  const warnings = check?.checks.filter((c) => c.level === "warn") ?? [];
  // What needs a look stays in view; what passed, the command and the cost of recording are folded
  // below the button, so that the panel fits on the screen while it is sticky.
  const problems = check?.checks.filter((c) => c.level !== "ok") ?? [];
  const passed = check?.checks.filter((c) => c.level === "ok") ?? [];
  const idle = !stale && !invalid && !readOnly && !locked && !launching && !queuing;
  const canLaunch = !!check?.can_launch && idle;
  const canQueue = !!check?.can_queue && idle;
  let why = "";
  if (readOnly) why = t("launch.why.readOnly");
  else if (locked) why = t("launch.why.locked");
  else if (invalid) why = t("launch.why.invalid");
  else if (check && !check.can_launch) why = t("launch.why.errors");
  return (
    <Panel className="flex flex-col gap-4 p-4" aria-busy={stale || undefined}>
      <h2 className="m-0 text-base font-semibold">{t("launch.before")}</h2>
      {error && <p role="alert" className="m-0 text-ui text-critical">{t("launch.checkError", { message: error })}</p>}
      {!check && !error && <p className="m-0 text-ui text-ink-2">{invalid ? t("launch.why.invalid") : t("launch.checking")}</p>}
      {check && (
        <>
          <section className="flex flex-col gap-3">
            <h3 className="m-0 text-ui font-medium">{t("launch.estimate")}</h3>
            <Estimate e={check.estimate} epochs={epochs} />
          </section>
          {problems.length > 0 && (
            <section className="flex flex-col gap-1">
              <h3 className="m-0 text-ui font-medium">{t("launch.checks")}</h3>
              <ul className="m-0 flex list-none flex-col p-0">
                {problems.map((c) => (
                  <CheckRow key={c.id} item={c} />
                ))}
              </ul>
            </section>
          )}
        </>
      )}
      {stale && check && <p role="status" className="m-0 text-xs text-ink-2">{t("launch.updating")}</p>}
      {confirming && warnings.length > 0 && (
        <div role="alertdialog" aria-label={t(confirming === "queue" ? "launch.queue.confirmTitle" : "launch.confirmTitle")} className="flex flex-col gap-3 rounded-control bg-warning-soft px-4 py-3">
          <p className="m-0 text-ui font-medium">{t(confirming === "queue" ? "launch.queue.confirmTitle" : "launch.confirmTitle")}</p>
          <ul className="m-0 flex list-disc flex-col gap-1 pl-5 text-ui">
            {warnings.map((w) => (
              <li key={w.id}>{w.detail}</li>
            ))}
          </ul>
          <div className="flex flex-wrap gap-2">
            <Button primary type="button" onClick={confirming === "queue" ? onQueue : onLaunch} disabled={launching || queuing}>
              {t(confirming === "queue" ? "launch.queue.confirmGo" : "launch.confirmGo")}
            </Button>
            <Button type="button" onClick={onCancel}>
              {t("common.cancel")}
            </Button>
          </div>
        </div>
      )}
      {launchError && <p role="alert" className="m-0 text-ui text-critical">{t("launch.launchError", { message: launchError })}</p>}
      {queueError && <p role="alert" className="m-0 text-ui text-critical">{t("launch.queue.error", { message: queueError })}</p>}
      {queued && (
        <p role="status" className="m-0 text-ui">
          {queued} <Link to="/live">{t("launch.queue.see")}</Link>
        </p>
      )}
      <div className="flex flex-col gap-2">
        <Button primary type="button" disabled={!canLaunch || !!confirming} onClick={onLaunch} aria-describedby={why ? "launch-why" : undefined} className="justify-center">
          {launching ? t("launch.launching") : t("launch.launch")}
        </Button>
        {why && (
          <p id="launch-why" className="m-0 text-xs text-ink-2">
            {why}
          </p>
        )}
        <Button type="button" disabled={!canQueue || !!confirming} onClick={onQueue} className="justify-center">
          {queuing ? t("launch.queue.adding") : t("launch.queue.add")}
        </Button>
        <p className="m-0 text-xs text-ink-2">{t("launch.detached")} {t("launch.queue.hint")}</p>
      </div>
      {check && (passed.length > 0 || check.command_text || check.overhead) && (
        <div className="flex flex-col gap-3 border-t border-rule-soft pt-4">
          {passed.length > 0 && (
            <Fold summary={t(passed.length === 1 ? "launch.checks.passed1" : "launch.checks.passedN", { n: passed.length })}>
              <ul className="m-0 flex list-none flex-col p-0">
                {passed.map((c) => (
                  <CheckRow key={c.id} item={c} />
                ))}
              </ul>
            </Fold>
          )}
          {check.command_text && (
            <Fold summary={t("launch.command")}>
              <CommandBox text={check.command_text} />
            </Fold>
          )}
          {check.overhead && (
            <Fold summary={t("launch.cost.title")}>
              <CostOfRecording o={check.overhead} />
            </Fold>
          )}
        </div>
      )}
    </Panel>
  );
}
