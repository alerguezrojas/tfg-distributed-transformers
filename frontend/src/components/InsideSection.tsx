import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../lib/api";
import { AlertsPanel } from "./inside/AlertsView";
import { ArchitecturePanel } from "./inside/ArchitectureViewPanel";
import { AttentionPanel } from "./inside/AttentionView";
import { EpochMapView } from "./inside/EpochMapView";
import { HistogramsPanel } from "./inside/HistogramsView";
import { LayerTimeView } from "./inside/LayerTimeView";
import { LlrdView } from "./inside/LlrdView";
import { Notice, queryStatus } from "./inside/common";
import { LevelList, Section, Tabs, type Tone } from "./ui/primitives";

const MONITOR_TABS = [
  ["epoch-map", "Layer x epoch"],
  ["layer-time", "Layer x time"],
  ["llrd", "LLRD check"],
  ["architecture", "Architecture"],
  ["attention", "Attention"],
  ["histograms", "Histograms"],
  ["alerts", "Alerts"],
] as const;
type TabId = (typeof MONITOR_TABS)[number][0];

/** "Inside the model": per-layer study, architecture figure, attention, histograms and alerts.
 * Without the monitor (``hasLayers`` false) only the alerts remain. */
export function InsideSection({ runId, hasLayers }: { runId: string; hasLayers: boolean }) {
  const [params, setParams] = useSearchParams();
  const [sample, setSample] = useState<number | null>(null);
  const tabs = hasLayers ? MONITOR_TABS : MONITOR_TABS.filter(([id]) => id === "alerts");
  // The tab lives in the URL (?tab=architecture), so a view can be linked to.
  const wanted = params.get("tab");
  const tab: TabId = tabs.find(([id]) => id === wanted)?.[0] ?? tabs[0][0];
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
    <Section title="Inside the model" description="What each layer did during training, from the monitor's samples of the run.">
      {!hasLayers && (
        <Notice command="--monitor">
          This run was trained without the monitor, so it has no per-layer statistics, architecture figure, attention
          or histograms. Train it again with the monitor on (<code>monitor.enabled: true</code>) to get them.
        </Notice>
      )}
      {hasLayers && <Readings runId={runId} />}
      <div className="flex flex-col gap-4">
        <Tabs label="Inside the model" tabs={tabs} value={tab} onChange={setTab} panelId="inside-panel" />
        <div role="tabpanel" id="inside-panel" aria-labelledby={`tab-${tab}`}>
          <TabPanel tab={tab} runId={runId} sample={sample} onSample={setSample} />
        </div>
      </div>
    </Section>
  );
}

function TabPanel(p: { tab: TabId; runId: string; sample: number | null; onSample: (i: number) => void }) {
  switch (p.tab) {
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
    case "alerts":
      return <AlertsPanel runId={p.runId} />;
  }
}

function StudyPanel({ tab, runId }: { tab: "epoch-map" | "llrd"; runId: string }) {
  const q = useQuery({ queryKey: ["layer-study", runId], queryFn: () => api.layerStudy(runId) });
  const status = queryStatus(q, "the layer study");
  if (status || !q.data) return status;
  return tab === "epoch-map" ? <EpochMapView study={q.data} /> : <LlrdView llrd={q.data.llrd} />;
}

function Readings({ runId }: { runId: string }) {
  const q = useQuery({ queryKey: ["layer-study", runId], queryFn: () => api.layerStudy(runId) });
  const readings = q.data?.readings ?? [];
  if (!readings.length) return null;
  return (
    <div>
      <h3 className="mb-1.5 text-ui font-medium">Readings</h3>
      <LevelList
        items={readings.map((r) => ({ level: (r.level === "warning" ? "warn" : "info") as Tone, text: r.message }))}
      />
    </div>
  );
}
