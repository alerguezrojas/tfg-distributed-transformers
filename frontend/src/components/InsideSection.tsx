import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../lib/live";
import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../lib/api";
import { namedBlocks } from "../lib/blocks";
import { AlertsPanel } from "./inside/AlertsView";
import { ArchitecturePanel } from "./inside/ArchitectureViewPanel";
import { AttentionPanel } from "./inside/AttentionView";
import { EmbeddingsView } from "./inside/EmbeddingsView";
import { EpochMapView } from "./inside/EpochMapView";
import { HistogramsPanel } from "./inside/HistogramsView";
import { LayerTimeView } from "./inside/LayerTimeView";
import { useT } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { InsideBench } from "./inside/InsideBench";
import { LlrdView } from "./inside/LlrdView";
import { Notice, queryStatus } from "./inside/common";
import { NoteList, Plate, Tabs, type Tone } from "./ui/primitives";

const MONITOR_TABS = [
  ["blocks", "inside.tab.blocks"],
  ["epoch-map", "inside.tab.change"],
  ["layer-time", "inside.tab.layerTime"],
  ["llrd", "inside.tab.llrd"],
  ["architecture", "inside.tab.architecture"],
  ["attention", "inside.tab.attention"],
  ["histograms", "inside.tab.histograms"],
  ["embeddings", "inside.tab.embeddings"],
  ["alerts", "inside.tab.alerts"],
] as const satisfies readonly (readonly [string, MessageKey])[];
type TabId = (typeof MONITOR_TABS)[number][0];

/** The body of the "Inside the model" page: per-layer study, architecture figure, attention,
 * histograms and alerts. Without the monitor (``hasLayers`` false) only the alerts remain. */
export function InsideSection({ runId, hasLayers, bestEpoch = null }: { runId: string; hasLayers: boolean; bestEpoch?: number | null }) {
  const t = useT();
  const [params, setParams] = useSearchParams();
  const [sample, setSample] = useState<number | null>(null);
  const shownTabs = hasLayers ? MONITOR_TABS : MONITOR_TABS.filter(([id]) => id === "alerts");
  const tabs = shownTabs.map(([id, key]) => [id, t(key)] as const);
  // The tab lives in the URL (?tab=architecture), so a view can be linked to.
  const wanted = params.get("tab");
  const tab: TabId = tabs.find(([id]) => id === wanted)?.[0] ?? tabs[0]?.[0] ?? "alerts";
  // Keep the other parameters (?theme=) when the tab changes.
  const setTab = (id: TabId) =>
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        next.set("tab", id);
        return next;
      },
      { replace: true },
    );

  return (
    <div className="flex flex-col gap-6">
      {!hasLayers && (
        <Notice command="--monitor">
          {t("inside.noMonitorA")}
          <code>monitor.enabled: true</code>
          {t("inside.noMonitorB")}
        </Notice>
      )}
      <div className="flex flex-col gap-4">
        <Tabs label={t("insidepage.title")} tabs={tabs} value={tab} onChange={setTab} panelId="inside-panel" />
        <div role="tabpanel" id="inside-panel" aria-labelledby={`tab-${tab}`}>
          <TabPanel tab={tab} runId={runId} bestEpoch={bestEpoch} sample={sample} onSample={setSample} />
        </div>
      </div>
    </div>
  );
}

function TabPanel(p: { tab: TabId; runId: string; bestEpoch: number | null; sample: number | null; onSample: (i: number) => void }) {
  switch (p.tab) {
    case "blocks":
      return (
        <div className="flex flex-col gap-4">
          <InsideBench runId={p.runId} bestEpoch={p.bestEpoch} />
          <Readings runId={p.runId} />
        </div>
      );
    case "epoch-map":
    case "llrd":
      return <StudyPanel tab={p.tab} runId={p.runId} />;
    case "layer-time":
      return <LayerTimeView runId={p.runId} />;
    case "architecture":
      return <ArchitecturePanel runId={p.runId} sample={p.sample} onSample={p.onSample} />;
    case "attention":
      return <AttentionPanel runId={p.runId} sample={p.sample} onSample={p.onSample} />;
    case "histograms":
      return <HistogramsPanel runId={p.runId} />;
    case "embeddings":
      return <EmbeddingsView runId={p.runId} />;
    case "alerts":
      return <AlertsPanel runId={p.runId} />;
  }
}

function StudyPanel({ tab, runId }: { tab: "epoch-map" | "llrd"; runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["layer-study", runId], queryFn: () => api.layerStudy(runId), refetchInterval: live });
  const status = queryStatus(q, t("inside.study"));
  if (status || !q.data) return status;
  return tab === "epoch-map" ? <EpochMapView study={q.data} /> : <LlrdView llrd={q.data.llrd} />;
}

function Readings({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["layer-study", runId], queryFn: () => api.layerStudy(runId), refetchInterval: live });
  const readings = q.data?.readings ?? [];
  if (!readings.length) return null;
  return (
    <Plate>
      <h3 className="mb-2 text-base font-semibold">{t("inside.readings")}</h3>
      <NoteList
        items={readings.map((r) => ({ level: (r.level === "warning" ? "warn" : "info") as Tone, text: namedBlocks(r.message) }))}
      />
    </Plate>
  );
}
