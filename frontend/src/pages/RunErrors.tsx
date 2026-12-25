import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { useOutletContext, useSearchParams } from "react-router-dom";
import { FromWeights } from "../components/inside/FromWeights";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { DynamicsView } from "../components/inside/DynamicsView";
import { ErrorsCtx, useErrors, type ErrorsContext } from "../components/errors/context";
import { LabelledSelect } from "../components/errors/common";
import { CalibrationView } from "../components/errors/CalibrationView";
import { ConfusionView } from "../components/errors/ConfusionView";
import { OperatingView } from "../components/errors/OperatingView";
import { PerClassView } from "../components/errors/PerClassView";
import { RocPrView } from "../components/errors/RocPrView";
import { SamplesView } from "../components/errors/SamplesView";
import { SubgroupsView } from "../components/errors/SubgroupsView";
import { TryImage } from "../components/errors/TryImage";
import { PageHead, Segmented } from "../components/ui/primitives";
import { type RunDetail } from "../lib/api";
import { errorsApi, type DataChoice, type Source } from "../lib/errorsApi";
import { useT } from "../i18n";
import { VIEW_LABELS, chosenView, epochLabel, intParam, orderedViews, thresholdParam, type ViewKey } from "../lib/errors";
import { useLiveMs } from "../lib/live";

const VIEWS: Record<ViewKey, () => React.JSX.Element> = {
  confusion: ConfusionView,
  "per-class": PerClassView,
  curves: RocPrView,
  calibration: CalibrationView,
  operating: OperatingView,
  samples: SamplesView,
  difficulty: Difficulty,
  subgroups: SubgroupsView,
};

/** Which samples the model learnt soon, late or never. */
function Difficulty() {
  return <DynamicsView runId={useErrors().id} />;
}

/** "Where and how does it go wrong?": eight views of the model's mistakes. The view, source, epoch,
 * data and threshold live in the URL; the views without data go last, dimmed, and say what they need. */
export function RunErrors() {
  const t = useT();
  const detail = useOutletContext<RunDetail>();
  const id = detail.run.id;
  const live = useLiveMs(id);
  const [params, setParams] = useSearchParams();
  const sourceParam = params.get("source");
  const wantedSource: Source | null = sourceParam === "test" || sourceParam === "val" ? sourceParam : null;
  const wantedEpoch = intParam(params.get("epoch"));
  const q = useQuery({
    queryKey: ["errors", id, "overview", wantedSource, wantedEpoch],
    queryFn: () => errorsApi.overview(id, wantedSource, wantedEpoch),
    refetchInterval: live,
    placeholderData: keepPreviousData,
    retry: false,
  });
  const set = (changes: Record<string, string | null>, reset: string[] = []) =>
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        for (const k of reset) next.delete(k);
        for (const [k, v] of Object.entries(changes)) {
          if (v == null) next.delete(k);
          else next.set(k, v);
        }
        return next;
      },
      { replace: true },
    );
  const ov = q.data;
  const dataParam = params.get("data");
  const thr = thresholdParam(params.get("thr"));
  const ctx = useMemo<ErrorsContext | null>(() => {
    if (!ov || !ov.available) return null;
    return {
      id,
      ov,
      scope: {
        source: ov.source === "test" ? "test" : "val",
        epoch: ov.source === "test" ? null : ov.epoch,
        data: dataParam === "full" || dataParam === "subset" ? (dataParam as DataChoice) : null,
        threshold: thr,
      },
      live,
      setData: (d) => set({ data: d }),
      setThreshold: (t) => set({ thr: t == null ? null : t.toFixed(2) }),
      openView: (key) => set({ view: key }),
    };
    // set only writes the URL; it does not need to be a dependency.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, ov, dataParam, thr, live]);

  const order = ov ? orderedViews(ov.views) : [];
  const view = chosenView(params.get("view"), order);
  const View = view ? VIEWS[view.key as ViewKey] : null;
  return (
    <Page className="flex flex-col gap-4">
      <PageHead
        title={t("err.title")}
        help={t("err.lead")}
        tabs={
          ov?.available && (
            <Segmented
              label={t("err.view")}
              options={order.map((v) => ({ value: v.key as ViewKey, label: VIEW_LABELS[v.key as ViewKey] ? t(VIEW_LABELS[v.key as ViewKey]) : v.label, muted: !v.available }))}
              value={(view?.key ?? "confusion") as ViewKey}
              onChange={(v) => set({ view: v })}
              look="tabs"
            />
          )
        }
      >
        {ov?.available && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            {ov.sources.filter((s) => s.available).length > 1 && (
              <Segmented
                label={t("err.source")}
                options={ov.sources.filter((s) => s.available).map((s) => ({ value: s.key as Source, label: s.label }))}
                value={ov.source as Source}
                onChange={(s) => set({ source: s }, ["epoch", "data"])}
              />
            )}
            {ov.source === "val" && ov.epochs.length > 0 && (
              <LabelledSelect label={t("chart.epoch")} value={ov.epoch ?? ""} onChange={(v) => set({ epoch: v })}>
                {ov.epochs.map((e) => (
                  <option key={e} value={e}>
                    {epochLabel(e, ov.best_epoch)}
                  </option>
                ))}
              </LabelledSelect>
            )}
          </div>
        )}
      </PageHead>
      <FromWeights key={`weights-${id}`} runId={id} blocks={false} />
      {q.isPending && <p className="text-ink-2">{t("err.loading")}</p>}
      {q.error && <Notice>{t("err.loadError", { message: q.error.message })}</Notice>}
      {ov && !ov.available && <Notice>{ov.reason ?? t("err.noData")}</Notice>}
      {ov && ov.available && ctx && (
        <ErrorsCtx.Provider value={ctx}>
          {view && !view.available && <Notice>{view.needs}</Notice>}
          {view?.available && View && <View />}
        </ErrorsCtx.Provider>
      )}
      {/* It needs a checkpoint, not the validation data of the views above. */}
      <TryImage key={id} runId={id} />
    </Page>
  );
}
