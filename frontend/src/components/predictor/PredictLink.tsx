import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { predictorHref } from "../../lib/predictor";

/** "Predict this configuration": opens the Predictor with the setup the run recorded. A run that
 * did not record what the predictor needs says what is missing instead. */
export function PredictLink({ runId }: { runId: string }) {
  const t = useT();
  const q = useQuery({ queryKey: ["prediction-setup", runId], queryFn: () => api.predictionSetup(runId) });
  const setup = q.data;
  if (!setup) return null;
  if (setup.available && setup.params) {
    return (
      <Link to={predictorHref(setup.params)} className="text-ui font-medium text-accent">
        {t("pred.link.predict")}
      </Link>
    );
  }
  return <span className="text-ui text-ink-2">{t("pred.link.cannot", { reason: setup.reason.charAt(0).toLowerCase() + setup.reason.slice(1) })}</span>;
}
