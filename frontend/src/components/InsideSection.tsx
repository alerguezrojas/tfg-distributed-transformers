import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../lib/api";
import { cn } from "../lib/utils";
import { AlertsPanel } from "./inside/AlertsView";
import { ArchitecturePanel } from "./inside/ArchitectureViewPanel";
import { AttentionPanel } from "./inside/AttentionView";
import { EpochMapView } from "./inside/EpochMapView";
import { HistogramsPanel } from "./inside/HistogramsView";
import { LlrdView } from "./inside/LlrdView";
import { Notice, queryStatus } from "./inside/common";
import { Badge, Card, CardBody, CardHeader, CardTitle } from "./ui/primitives";

const MONITOR_TABS = [
  ["epoch-map", "Layer x epoch"],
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
  const setTab = (id: TabId) => setParams({ tab: id }, { replace: true });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Inside the model</CardTitle>
        <p className="text-sm text-muted-foreground">
          What each layer did during training, from the monitor&apos;s samples of the run.
        </p>
      </CardHeader>
      <CardBody className="flex flex-col gap-4">
        {!hasLayers && (
          <Notice>
            This run was trained without the monitor, so it has no per-layer statistics, architecture figure, attention or
            histograms. Enable it with <code>monitor.enabled: true</code> (or <code>--monitor</code>) to get them.
          </Notice>
        )}
        {hasLayers && <Readings runId={runId} />}
        <div role="tablist" aria-label="Inside the model" className="flex flex-wrap gap-1 border-b border-border">
          {tabs.map(([id, label]) => (
            <button
              key={id}
              role="tab"
              id={`tab-${id}`}
              aria-selected={tab === id}
              aria-controls="inside-panel"
              onClick={() => setTab(id)}
              className={cn(
                "-mb-px border-b-2 px-3 py-2 text-sm transition-colors focus-visible:outline-2 focus-visible:outline-primary",
                tab === id
                  ? "border-primary font-medium text-foreground"
                  : "border-transparent text-muted-foreground hover:text-foreground",
              )}
            >
              {label}
            </button>
          ))}
        </div>
        <div role="tabpanel" id="inside-panel" aria-labelledby={`tab-${tab}`}>
          <Panel tab={tab} runId={runId} sample={sample} onSample={setSample} />
        </div>
      </CardBody>
    </Card>
  );
}

function Panel(p: { tab: TabId; runId: string; sample: number | null; onSample: (i: number) => void }) {
  switch (p.tab) {
    case "epoch-map":
    case "llrd":
      return <StudyPanel tab={p.tab} runId={p.runId} />;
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
      <h3 className="mb-1 text-sm font-semibold">Readings</h3>
      <ul className="flex flex-col gap-1 text-sm">
        {readings.map((r) => (
          <li key={r.code} className="flex items-baseline gap-2">
            <Badge tone={r.level === "warning" ? "warn" : "info"}>{r.level === "warning" ? "Warning" : "Note"}</Badge>
            <span>{r.message}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
