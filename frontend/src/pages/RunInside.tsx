import { useOutletContext, useSearchParams } from "react-router-dom";
import { InsideSection } from "../components/InsideSection";
import { InsideBench } from "../components/inside/InsideBench";
import { InsideTour } from "../components/inside/InsideTour";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import { PageTitle, Segmented } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";

type Mode = "tour" | "bench";

/** "Inside the model": a guided tour of the run's network (the entry) and a workbench with
 * metric, epoch and block linked, followed by every view of the per-layer study. Old links with
 * ``?tab=`` open the workbench on that view. */
export function RunInside() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  const [params, setParams] = useSearchParams();
  const id = detail.run.id;
  const best = detail.verdict.best_epoch ?? null;
  const mode: Mode = params.get("mode") === "bench" || params.has("tab") ? "bench" : "tour";
  const setMode = (m: Mode) => {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        if (m === "bench") next.set("mode", "bench");
        else {
          next.delete("mode");
          next.delete("tab");
        }
        return next;
      },
      { replace: true },
    );
    window.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });
  };

  return (
    <Page className="flex flex-col gap-8">
      <header className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
        <div className="flex max-w-2xl flex-col gap-3">
          <PageTitle>{t(mode === "tour" && detail.has_layers ? "tour.title" : "insidepage.title")}</PageTitle>
          <p className="m-0 text-base text-ink-2">{t(mode === "tour" && detail.has_layers ? "tour.lead" : "insidepage.lead")}</p>
        </div>
        {detail.has_layers && (
          <Segmented
            label={t("inside.mode")}
            options={[
              { value: "tour", label: t("inside.mode.tour") },
              { value: "bench", label: t("inside.mode.bench") },
            ]}
            value={mode}
            onChange={setMode}
          />
        )}
      </header>
      {!detail.has_layers ? (
        <InsideSection runId={id} hasLayers={false} />
      ) : mode === "tour" ? (
        <InsideTour runId={id} bestEpoch={best} onBench={() => setMode("bench")} />
      ) : (
        <>
          <InsideBench runId={id} bestEpoch={best} />
          <section aria-labelledby="all-views" className="flex flex-col gap-4 border-t border-rule pt-8">
            <h2 id="all-views" className="m-0 text-xl font-semibold tracking-[-0.01em]">{t("inside.allViews")}</h2>
            <InsideSection runId={id} hasLayers />
          </section>
        </>
      )}
    </Page>
  );
}
