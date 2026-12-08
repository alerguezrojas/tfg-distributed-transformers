import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useT } from "../../i18n";
import { api, caseImageUrl } from "../../lib/api";
import { useLiveMs } from "../../lib/live";
import { camCaption, stripNote } from "../../lib/monitorCharts";
import { Select } from "../ui/primitives";
import { HowToRead, Notice, queryStatus } from "./common";

/** Grad-CAM evolution: one case of the monitor's panel across (up to eight) evenly spaced epochs,
 * each map captioned with the class it explains. */
export function CamEvolutionView({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const [k, setK] = useState(0);
  const cases = useQuery({ queryKey: ["cases", runId], queryFn: () => api.cases(runId), refetchInterval: live });
  const set = cases.data;
  const evolution = useQuery({
    queryKey: ["cam-evolution", runId, k],
    queryFn: () => api.camEvolution(runId, k),
    refetchInterval: live,
    enabled: !!set?.available,
  });

  const status = queryStatus(cases, t("camev.what"));
  if (status || !set) return status;
  if (!set.available) return <Notice>{set.reason ?? t("camev.none")}</Notice>;
  if (!set.cases.some((c) => c.has_cam) && evolution.data?.total === 0) return <Notice command="monitor.gradcam: 16">{t("camev.noMaps")}</Notice>;

  const name = (i: number) => set.classes[i] ?? String(i);
  const ev = evolution.data;
  return (
    <div className="flex flex-col gap-4">
      <label className="flex w-fit flex-col gap-1 text-ui">
        <span className="text-ink-2">{t("camev.pick")}</span>
        <Select value={k} onChange={(e) => setK(Number(e.target.value))}>
          {set.cases.map((c) => (
            <option key={c.index} value={c.index}>
              {t("camev.option", { n: c.index + 1, label: name(c.label) })}
            </option>
          ))}
        </Select>
      </label>
      {evolution.isPending ? (
        <p className="text-ink-2">{t("status.loading", { what: t("camev.what") })}</p>
      ) : evolution.error ? (
        <Notice>{t("status.error", { what: t("camev.what"), message: evolution.error.message })}</Notice>
      ) : !ev || ev.epochs.length === 0 ? (
        <Notice command="monitor.gradcam: 16">{t("camev.noMaps")}</Notice>
      ) : (
        <>
          <ol className="m-0 grid list-none grid-cols-2 gap-3 p-0 sm:grid-cols-4 lg:grid-cols-5">
            <li className="flex flex-col gap-1.5">
              <img
                src={caseImageUrl(runId, ev.index, "tissue", null)}
                alt={t("camev.originalAlt", { n: ev.index + 1, label: name(ev.label) })}
                className="aspect-square w-full rounded-image object-cover"
              />
              <span className="text-ui text-ink-2">{t("camev.original", { label: name(ev.label) })}</span>
            </li>
            {ev.epochs.map((e) => (
              <li key={e.epoch} className="flex flex-col gap-1.5">
                <img
                  src={caseImageUrl(runId, ev.index, "cam", e.epoch)}
                  alt={camCaption(ev, e)}
                  loading="lazy"
                  className="aspect-square w-full rounded-image object-cover"
                />
                <span className="text-ui text-ink-2">{camCaption(ev, e)}</span>
              </li>
            ))}
          </ol>
          <p className="text-ui text-ink-2">{stripNote(ev.epochs.length, ev.total)}</p>
        </>
      )}
      <HowToRead>{t("camev.how")}</HowToRead>
    </div>
  );
}
