import { useQuery } from "@tanstack/react-query";
import { useOutletContext, useSearchParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import { queryStatus, Notice } from "../components/inside/common";
import { CurvesView } from "../components/training/CurvesView";
import { PaceView } from "../components/training/PaceView";
import { ReplayView } from "../components/training/ReplayView";
import { SystemView } from "../components/training/SystemView";
import { PageTitle, Segmented } from "../components/ui/primitives";
import { api, type RunDetail, type TrainingView } from "../lib/api";
import { useLiveMs } from "../lib/live";
import { VIEW_LABELS, availability, chosenView, needsOf, orderedViews, type ViewKey } from "../lib/training";

/** "How did training go?": the curves, the pace and the load of the machine, one view at a time.
 * The views without data go last, dimmed; choosing one says which option produces it. */
export function RunTraining() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  const id = detail.run.id;
  const live = useLiveMs(id);
  const q = useQuery({ queryKey: ["training", id], queryFn: () => api.training(id), refetchInterval: live });
  return (
    <Page className="flex flex-col gap-5">
      <header className="flex flex-col gap-1.5">
        <PageTitle>{t("training.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">
          {t("training.lead")}
        </p>
      </header>
      {queryStatus(q, t("training.data")) ?? (q.data && <TrainingViews detail={detail} training={q.data} />)}
    </Page>
  );
}

function TrainingViews({ detail, training }: { detail: RunDetail; training: TrainingView }) {
  const t = useT();
  const [params, setParams] = useSearchParams();
  const avail = availability(training);
  const order = orderedViews(avail);
  const view = chosenView(params.get("view"), order);
  // The view lives in the URL (?view=pace), keeping the other parameters (?theme=).
  const choose = (v: ViewKey) =>
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        next.set("view", v);
        return next;
      },
      { replace: true },
    );

  return (
    <div className="flex flex-col gap-6">
      <Segmented
        label={t("training.view")}
        options={order.map((v) => ({ value: v, label: t(VIEW_LABELS[v]), muted: !avail[v] }))}
        value={view}
        onChange={choose}
        className="self-start"
      />
      {avail[view] ? (
        <>
          {view === "curves" && <CurvesView detail={detail} curves={training.curves} />}
          {view === "replay" && <ReplayView detail={detail} />}
          {view === "pace" && <PaceView pace={training.pace} />}
          {view === "system" && <SystemView system={training.system} />}
        </>
      ) : (
        <Notice>{needsOf(training, view)}</Notice>
      )}
    </div>
  );
}
