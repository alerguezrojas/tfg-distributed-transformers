import { useQuery } from "@tanstack/react-query";
import { useOutletContext, useSearchParams } from "react-router-dom";
import { LivePrediction, LiveSignals } from "../components/console/LiveCharts";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import { queryStatus, Notice } from "../components/inside/common";
import { CurvesView } from "../components/training/CurvesView";
import { PaceView } from "../components/training/PaceView";
import { ReplayView } from "../components/training/ReplayView";
import { SystemView } from "../components/training/SystemView";
import { PageHead, Section, Segmented } from "../components/ui/primitives";
import { api, type RunDetail, type TrainingView } from "../lib/api";
import { useRunStream } from "../lib/consoleStream";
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
    <Page className="flex flex-col gap-4">
      {q.data ? (
        <TrainingViews detail={detail} training={q.data} />
      ) : (
        <>
          <PageHead title={t("training.title")} help={t("training.lead")} />
          {queryStatus(q, t("training.data"))}
        </>
      )}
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
    <>
      <PageHead
        title={t("training.title")}
        help={t("training.lead")}
        tabs={
          <Segmented
            label={t("training.view")}
            options={order.map((v) => ({ value: v, label: t(VIEW_LABELS[v]), muted: !avail[v] }))}
            value={view}
            onChange={choose}
            look="tabs"
          />
        }
      />
      {avail[view] ? (
        <>
          {view === "curves" && <CurvesView detail={detail} curves={training.curves} />}
          {view === "replay" && <ReplayView detail={detail} />}
          {view === "pace" && (
            <>
              <PaceView pace={training.pace} />
              <FromEvents key={detail.run.id} runId={detail.run.id} />
            </>
          )}
          {view === "system" && <SystemView system={training.system} />}
        </>
      ) : (
        <Notice>{needsOf(training, view)}</Notice>
      )}
    </>
  );
}

/** From the stream of the run: each batch and what the predictor said against what it took. */
function FromEvents({ runId }: { runId: string }) {
  const t = useT();
  const { state } = useRunStream(runId);
  // Without the events of the run there is nothing measured to compare with; its batches can come from
  // the table of an older run.
  const hasEvents = state.header != null || state.timeline.length > 0;
  return (
    <>
      {state.batches.points.length > 0 && (
        <Section title={t("pace.batches")} description={t("pace.batchesDesc")}>
          <LiveSignals state={state} rest />
        </Section>
      )}
      {hasEvents && (
        <Section title={t("console.prediction")} description={t("console.predictionDesc")}>
          <LivePrediction runId={runId} state={state} />
        </Section>
      )}
    </>
  );
}
