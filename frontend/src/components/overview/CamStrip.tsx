import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useT } from "../../i18n";
import { api, caseImageUrl } from "../../lib/api";
import { camCaption, stripNote } from "../../lib/monitorCharts";

/** Where the model looked in one case at (up to eight) evenly spaced epochs, each map captioned with
 * the class it explains. Closed until somebody asks: it is one image per epoch. */
export function CamStrip({ runId, k }: { runId: string; k: number }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const q = useQuery({ queryKey: ["cam-evolution", runId, k], queryFn: () => api.camEvolution(runId, k), enabled: open });
  const ev = q.data;
  return (
    <details className="text-ui" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary className="w-fit text-ink-2 select-none hover:text-ink">{t("camev.open")}</summary>
      <div className="flex flex-col gap-2 pt-3">
        {q.isLoading && <p className="m-0 text-ink-2">{t("status.loading", { what: t("camev.what") })}</p>}
        {q.error && <p className="m-0 text-ink-2">{t("status.error", { what: t("camev.what"), message: q.error.message })}</p>}
        {ev && (
          <>
            <ol className="m-0 grid list-none grid-cols-2 gap-3 p-0 sm:grid-cols-4 xl:grid-cols-8">
              {ev.epochs.map((e) => (
                <li key={e.epoch} className="flex flex-col gap-1.5">
                  <img src={caseImageUrl(runId, ev.index, "cam", e.epoch)} alt={camCaption(ev, e)} loading="lazy" className="aspect-square w-full rounded-image object-cover" />
                  <span className="text-ink-2">{camCaption(ev, e)}</span>
                </li>
              ))}
            </ol>
            <p className="m-0 max-w-[80ch] text-ink-2">
              {stripNote(ev.epochs.length, ev.total)} {t("camev.how")} {t("cam.caveat")}
            </p>
          </>
        )}
      </div>
    </details>
  );
}
