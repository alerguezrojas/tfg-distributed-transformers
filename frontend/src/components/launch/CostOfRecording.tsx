import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { OverheadView } from "../../lib/api";
import { fmtInt } from "../../lib/format";

type Scope = "model" | "family" | "other";
const SCOPE_KEY = { model: "launch.cost.scopeModel", family: "launch.cost.scopeFamily", other: "launch.cost.scopeOther" } as const satisfies Record<Scope, string>;

/** Runs the figure comes from: how close they are to the form's model, and links to them. */
function Evidence({ scope, n, models, runIds }: { scope: Scope; n: number; models: string[]; runIds: string[] }) {
  const t = useT();
  return (
    <p className="m-0 text-xs text-ink-2">
      {t(SCOPE_KEY[scope], { n: fmtInt(n), models: models.join(", ") })}{" "}
      {runIds.map((id, i) => (
        <span key={id}>
          {i > 0 && ", "}
          <Link to={`/runs/${id}`}>{id}</Link>
        </span>
      ))}
    </p>
  );
}

/** What the recording options of the form cost, as measured in earlier runs (never a prediction),
 * with the controlled measure of docs/inspeccion.md as a reference. */
export function CostOfRecording({ o }: { o: OverheadView }) {
  const t = useT();
  const { monitor, deep } = o;
  return (
    <section className="flex flex-col gap-3" aria-label={t("launch.cost.title")}>
      <h3 className="m-0 text-ui font-medium">{t("launch.cost.title")}</h3>
      {o.monitor_on && (
        <div className="flex flex-col gap-1">
          {monitor ? (
            <>
              <p className="m-0 text-ui">{t("launch.cost.monitor", { seconds: fmtInt(monitor.capture_s, 1), pct: fmtInt(monitor.capture_pct, 1), epoch: fmtInt(monitor.epoch_s, 1) })}</p>
              <Evidence scope={monitor.scope} n={monitor.n_runs} models={monitor.models} runIds={monitor.run_ids} />
              <p className="m-0 text-xs text-ink-2">{t("launch.cost.monitorNote")}</p>
            </>
          ) : (
            <p className="m-0 text-ui text-ink-2">{t(o.model_runs ? "launch.cost.monitorNoneModel" : "launch.cost.monitorNone")}</p>
          )}
        </div>
      )}
      {o.deep_on && (
        <div className="flex flex-col gap-1">
          {deep ? (
            <>
              <p className="m-0 text-ui">{t("launch.cost.deep", { factor: fmtInt(deep.factor, 1) })}</p>
              <Evidence scope={deep.scope} n={deep.n_runs} models={deep.models} runIds={deep.run_ids} />
            </>
          ) : (
            <p className="m-0 text-ui text-ink-2">{t(o.model_runs ? "launch.cost.deepNoneModel" : "launch.cost.deepNone")}</p>
          )}
        </div>
      )}
      <p className="m-0 text-xs text-ink-2">{t("launch.cost.reference", { pct: fmtInt(o.reference_monitor_pct), factor: fmtInt(o.reference_deep_factor, 1), source: o.reference_source })}</p>
    </section>
  );
}
