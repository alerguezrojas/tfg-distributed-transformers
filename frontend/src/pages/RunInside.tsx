import { lazy, Suspense } from "react";
import { useOutletContext, useSearchParams } from "react-router-dom";
import { InsideSection } from "../components/InsideSection";
import { CLOUD_ONLY_PARAMS } from "../components/inside/cloudParams";
import { NET_ONLY_PARAMS } from "../components/inside/netParams";
import { InsideTour } from "../components/inside/InsideTour";
import { XRAY_ONLY_PARAMS, XrayView } from "../components/inside/XrayView";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import { PageHead, Segmented } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";
import { cn } from "../lib/utils";

/** three.js is only downloaded when somebody opens a 3D view. */
const Cloud3D = lazy(() => import("../components/inside/Cloud3D").then((m) => ({ default: m.Cloud3D })));
const Net3D = lazy(() => import("../components/inside/Net3D").then((m) => ({ default: m.Net3D })));

type Mode = "cloud" | "net" | "tour" | "bench" | "xray";

/** "Inside the model": the cloud of images that shows how it learns (the entry, when the run saved their
 * vectors), the network in 3D (``?mode=net``, if it was recorded), a guided tour of what the monitor measured
 * in it (``?mode=tour``; the entry of the other runs), a workbench with
 * metric, epoch and block linked, followed by every view of the per-layer study, and, when the run
 * has a radiograph, the X-ray mode (``?mode=xray``). Old links with ``?tab=`` open the workbench on
 * that view. */
export function RunInside() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  const [params, setParams] = useSearchParams();
  const id = detail.run.id;
  const best = detail.verdict.best_epoch ?? null;
  const xray = detail.has_xray;
  const asked = params.get("mode");
  const net = detail.has_flow;
  const cloud = detail.has_cloud;
  const entry: Mode = cloud ? "cloud" : net ? "net" : "tour";
  const has: Record<string, boolean> = { cloud, net, xray, tour: true, bench: true };
  // Links to a step of the network from before the cloud have no mode; the ones with ``tab``, neither.
  const step = [...NET_ONLY_PARAMS, "sample", "block", "head"].some((k) => params.has(k));
  const wanted = asked === "xray" && xray ? "xray" : params.has("tab") ? "bench" : (asked ?? (step ? "net" : entry));
  const mode = has[wanted] ? (wanted as Mode) : entry;
  // The scroll goes back to the top by itself when the mode changes (useScrollRestoration).
  const setMode = (m: Mode) => {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        if (m !== "xray") for (const k of XRAY_ONLY_PARAMS) next.delete(k);
        if (m !== "cloud") for (const k of CLOUD_ONLY_PARAMS) next.delete(k);
        if (m !== "net") for (const k of NET_ONLY_PARAMS) next.delete(k);
        if (m !== entry) next.set("mode", m);
        else next.delete("mode");
        if (m !== "bench") next.delete("tab");
        return next;
      },
      { replace: true },
    );
  };

  return (
    <Page className={cn("flex flex-col", mode === "net" || mode === "cloud" ? "max-w-none gap-3" : "gap-4")}>
      <PageHead
        title={t(mode === "cloud" ? "cloud.title" : mode === "net" ? "net.title" : mode === "tour" && detail.has_layers ? "tour.title" : "insidepage.title")}
        help={t(mode === "cloud" ? "cloud.lead" : mode === "net" ? "net.lead" : mode === "xray" ? "xray.lead" : mode === "tour" && detail.has_layers ? "tour.lead" : "insidepage.lead")}
        tabs={(detail.has_layers || xray || net || cloud) && (
          <Segmented
            look="tabs"
            label={t("inside.mode")}
            options={[
              ...(cloud ? [{ value: "cloud" as const, label: t("inside.mode.cloud") }] : []),
              ...(net ? [{ value: "net" as const, label: t("inside.mode.net") }] : []),
              { value: "tour", label: t("inside.mode.tour") },
              { value: "bench", label: t("inside.mode.bench") },
              ...(xray ? [{ value: "xray" as const, label: t("inside.mode.xray") }] : []),
            ]}
            value={mode}
            onChange={setMode}
          />
        )}
      />
      {mode === "cloud" ? (
        <Suspense fallback={<p className="text-ink-2">{t("status.loading", { what: t("cloud.what") })}</p>}>
          <Cloud3D runId={id} />
        </Suspense>
      ) : mode === "net" ? (
        <Suspense fallback={<p className="text-ink-2">{t("status.loading", { what: t("net.what") })}</p>}>
          <Net3D runId={id} />
        </Suspense>
      ) : mode === "xray" ? (
        <XrayView runId={id} bestEpoch={best} />
      ) : !detail.has_layers ? (
        <InsideSection runId={id} hasLayers={false} />
      ) : mode === "tour" ? (
        <InsideTour runId={id} bestEpoch={best} onBench={() => setMode("bench")} />
      ) : (
        <InsideSection runId={id} hasLayers bestEpoch={best} />
      )}
    </Page>
  );
}
