import { lazy, Suspense } from "react";
import { useOutletContext, useSearchParams } from "react-router-dom";
import { InsideSection } from "../components/InsideSection";
import { CLOUD_ONLY_PARAMS } from "../components/inside/cloudParams";
import { NET_ONLY_PARAMS } from "../components/inside/netParams";
import { DEPTH_ONLY_PARAMS } from "../components/inside/depthParams";
import { DepthView } from "../components/inside/DepthView";
import { DiagnosisView } from "../components/inside/DiagnosisView";
import { FromWeights } from "../components/inside/FromWeights";
import { InsideTour } from "../components/inside/InsideTour";
import { XRAY_ONLY_PARAMS, XrayView } from "../components/inside/XrayView";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { PageHead, Segmented } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";
import { cn } from "../lib/utils";

/** three.js is only downloaded when somebody opens a 3D view. */
const Cloud3D = lazy(() => import("../components/inside/Cloud3D").then((m) => ({ default: m.Cloud3D })));
const Sheets3D = lazy(() => import("../components/inside/Sheets3D").then((m) => ({ default: m.Sheets3D })));
const Relief3D = lazy(() => import("../components/inside/Relief3D").then((m) => ({ default: m.Relief3D })));
const Net3D = lazy(() => import("../components/inside/Net3D").then((m) => ({ default: m.Net3D })));

/** The three sections of the page and the views of each one, in the order they are offered. ``?mode=`` keeps the view. */
const SECTIONS = {
  learns: ["cloud", "sheets", "relief"],
  works: ["net", "tour", "depth", "xray"],
  diagnosis: ["answers", "bench"],
} as const;
type SectionId = keyof typeof SECTIONS;
type Mode = (typeof SECTIONS)[SectionId][number];
const IDS = Object.keys(SECTIONS) as SectionId[];

/** Title and lead of the page in each view. */
const HEAD: Record<Mode, [MessageKey, MessageKey]> = {
  cloud: ["cloud.title", "cloud.lead"],
  sheets: ["cloud.title", "sheets.lead"],
  relief: ["cloud.title", "relief.lead"],
  net: ["net.title", "net.lead"],
  tour: ["tour.title", "tour.lead"],
  depth: ["insidepage.title", "depth.lead"],
  xray: ["insidepage.title", "xray.lead"],
  answers: ["insidepage.title", "diag.lead"],
  bench: ["insidepage.title", "insidepage.lead"],
};

function modeAsked(params: URLSearchParams): string | null {
  const asked = params.get("mode");
  if (asked !== "xray" && params.has("tab")) return "bench";
  if (asked) return asked;
  // Links to a step of the network from before the cloud have no mode.
  return [...NET_ONLY_PARAMS, "sample", "block", "head"].some((k) => params.has(k)) ? "net" : null;
}

/** The views that share the followed images, their colours and the epoch that plays. */
const FILMS: readonly Mode[] = SECTIONS.learns;

/** "Inside the model", in three sections: how it learns (the followed images as a cloud, block by block and by their error), how it
 * works (the network in 3D, step by step, in which block it decides and the X-ray of a real step) and the diagnosis (what went well and wrong,
 * with every measure layer by layer behind it). Old links with ``?tab=`` open the layers on that view. */
export function RunInside() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  const [params, setParams] = useSearchParams();
  const id = detail.run.id;
  const best = detail.verdict.best_epoch ?? null;
  const has: Record<Mode, boolean> = {
    cloud: detail.has_cloud, sheets: detail.has_sheets, relief: detail.has_cloud, net: detail.has_flow, tour: detail.has_layers, depth: detail.has_depth, xray: detail.has_xray, answers: true, bench: true,
  };
  const entry: Mode = has.cloud ? "cloud" : "answers";
  const asked = modeAsked(params);
  const mode: Mode = asked != null && asked in has && has[asked as Mode] ? (asked as Mode) : entry;
  const viewsOf = (s: SectionId): Mode[] => SECTIONS[s].filter((m) => has[m]);
  const section = IDS.find((s) => (SECTIONS[s] as readonly Mode[]).includes(mode)) ?? "diagnosis";
  const sections = IDS.filter((s) => viewsOf(s).length > 0);
  const views = viewsOf(section);
  // The scroll goes back to the top by itself when the mode changes (useScrollRestoration).
  const setMode = (m: Mode) => {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        if (m !== "xray") for (const k of XRAY_ONLY_PARAMS) next.delete(k);
        if (!FILMS.includes(m)) for (const k of CLOUD_ONLY_PARAMS) next.delete(k);
        if (m !== "depth" && m !== "sheets") for (const k of DEPTH_ONLY_PARAMS) next.delete(k);
        if (m !== "net") for (const k of NET_ONLY_PARAMS) next.delete(k);
        if (m !== entry) next.set("mode", m);
        else next.delete("mode");
        if (m !== "bench") next.delete("tab");
        return next;
      },
      { replace: true },
    );
  };
  const [title, lead] = HEAD[mode];

  return (
    <Page className={cn("flex flex-col", mode === "net" || FILMS.includes(mode) ? "max-w-none gap-3" : "gap-4")}>
      <PageHead
        title={t(title)}
        help={t(lead)}
        tabs={sections.length > 1 && (
          <Segmented
            look="tabs"
            label={t("inside.sections")}
            options={sections.map((s) => ({ value: s, label: t(`inside.section.${s}`) }))}
            value={section}
            onChange={(s) => setMode(viewsOf(s)[0] ?? "answers")}
          />
        )}
      />
      {views.length > 1 && (
        <Segmented
          className="self-start"
          label={t("inside.mode")}
          options={views.map((m) => ({ value: m, label: t(`inside.mode.${m}`) }))}
          value={mode}
          onChange={setMode}
        />
      )}
      <FromWeights key={id} runId={id} blocks={!detail.has_sheets || mode === "depth" || mode === "sheets"} />
      <Body mode={mode} detail={detail} best={best} onBench={() => setMode("bench")} runId={id} />
    </Page>
  );
}

function Body({ mode, detail, runId, best, onBench }: { mode: Mode; detail: RunDetail; runId: string; best: number | null; onBench: () => void }) {
  const t = useT();
  switch (mode) {
    case "cloud":
      return (
        <Suspense fallback={<p className="text-ink-2">{t("status.loading", { what: t("cloud.what") })}</p>}>
          <Cloud3D key={runId} runId={runId} />
        </Suspense>
      );
    case "sheets":
      return (
        <Suspense fallback={<p className="text-ink-2">{t("status.loading", { what: t("sheets.what") })}</p>}>
          <Sheets3D key={runId} runId={runId} />
        </Suspense>
      );
    case "relief":
      return (
        <Suspense fallback={<p className="text-ink-2">{t("status.loading", { what: t("relief.what") })}</p>}>
          <Relief3D key={runId} runId={runId} />
        </Suspense>
      );
    case "net":
      return (
        <Suspense fallback={<p className="text-ink-2">{t("status.loading", { what: t("net.what") })}</p>}>
          <Net3D runId={runId} />
        </Suspense>
      );
    case "xray":
      return <XrayView runId={runId} bestEpoch={best} />;
    case "tour":
      return <InsideTour runId={runId} bestEpoch={best} onBench={onBench} />;
    case "depth":
      return <DepthView runId={runId} />;
    case "answers":
      return <DiagnosisView runId={runId} />;
    case "bench":
      return <InsideSection runId={runId} hasLayers={detail.has_layers} bestEpoch={best} />;
  }
}
