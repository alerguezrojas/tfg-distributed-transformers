import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type RunRow } from "../../lib/api";
import { datasetName, modelName } from "../../lib/names";
import { fmtDate, fmtMetric } from "../../lib/utils";

/** How the run stands among the finished ones of its dataset, by the same metric and figures as the
 * cards of Runs. Nothing while it trains or with nothing to compare it with. */
export function Standing({ run }: { run: RunRow }) {
  const t = useT();
  // Another run may have finished since; the state is in the key because it decides whether it competes.
  const { data } = useQuery({ queryKey: ["standing", run.id, run.state], queryFn: () => api.standing(run.id) });
  if (!data) return null;
  const gap = Math.abs(data.value - data.rival_value);
  const which = data.place > 1 ? "standing.place" : gap === 0 ? "standing.tied" : "standing.best";
  return (
    <p className="m-0 max-w-[80ch] text-ui text-ink-2">
      {t(which, { place: data.place, n: data.n_runs, dataset: datasetName(data.dataset), metric: data.metric_name, gap: gap < 0.0005 ? "< 0.001" : fmtMetric(gap) })}{" "}
      <Link to={`/runs/${encodeURIComponent(data.rival_id)}`}>
        {modelName(data.rival_model)}, {fmtDate(data.rival_started_at)}
      </Link>{" "}
      ({fmtMetric(data.rival_value)}).
    </p>
  );
}
