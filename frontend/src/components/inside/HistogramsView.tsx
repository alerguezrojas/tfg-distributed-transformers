import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { useMemo, useState } from "react";
import { api } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { histogramOption, ridgeOption } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { Panel, Segmented, Select } from "../ui/primitives";
import { HowToRead, Notice, Slider, queryStatus } from "./common";

/** Which epochs the stacked view draws, when it cannot draw them all. */
export function shownEpochsNote(all: number[], shown: number[]): string {
  if (shown.length >= all.length) return "Epoch by epoch: every epoch is shown.";
  return `Epoch by epoch: ${shown.length} of ${all.length} epochs are drawn (${shown.join(", ")}); the rest are skipped to keep the lines apart.`;
}

export function HistogramsPanel({ runId }: { runId: string }) {
  const { dark } = useTheme();
  const [kind, setKind] = useState<string | undefined>(undefined);
  const [group, setGroup] = useState<string | undefined>(undefined);
  const [epochIdx, setEpochIdx] = useState<number | null>(null);
  const live = useLiveMs(runId);
  const q = useQuery({
    queryKey: ["histograms", runId, kind, group],
    queryFn: () => api.histograms(runId, kind, group),
    refetchInterval: live,
    placeholderData: keepPreviousData,
  });
  const set = q.data?.data ?? null;
  const idx = set ? Math.min(epochIdx ?? set.epochs.length - 1, set.epochs.length - 1) : 0;
  const epoch = set?.epochs[idx] ?? 0;
  const bars = useMemo(() => (set ? histogramOption(set, epoch, themeFor(dark)) : null), [set, epoch, dark]);
  const ridge = useMemo(() => (set ? ridgeOption(set, themeFor(dark)) : null), [set, dark]);

  const status = queryStatus(q, "the histograms");
  if (status || !q.data) return status;
  if (!set || !bars || !ridge) {
    return <Notice>This run did not record weight or gradient histograms (they need the monitor).</Notice>;
  }
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        {q.data.kinds.length > 1 && (
          <Segmented
            label="Histogram of"
            options={q.data.kinds.map((k) => ({ value: k, label: k === "weights" ? "Weights" : "Gradients" }))}
            value={set.kind}
            onChange={setKind}
          />
        )}
        <label className="flex flex-col gap-1 text-ui">
          <span className="text-ink-2">Layer group</span>
          <Select value={set.group} onChange={(e) => setGroup(e.target.value)}>
            {set.groups.map((g) => (
              <option key={g} value={g}>
                {g}
              </option>
            ))}
          </Select>
        </label>
        {set.epochs.length > 1 && (
          <Slider
            label="Epoch"
            max={set.epochs.length - 1}
            value={idx}
            text={(i) => String(set.epochs[i] ?? "-")}
            onCommit={setEpochIdx}
          />
        )}
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel className="px-5 py-4 sm:px-6">
          <EChart option={bars} height={300} label={`${set.group} ${set.kind} at epoch ${epoch}`} />
        </Panel>
        <Panel className="px-5 py-4 sm:px-6">
          <EChart option={ridge} height={300} label={`${set.group} ${set.kind} epoch by epoch`} />
        </Panel>
      </div>
      <p className="text-ui text-ink-2">{shownEpochsNote(set.epochs, set.ridge_epochs)}</p>
      <HowToRead>{q.data.how_to_read}</HowToRead>
    </div>
  );
}
