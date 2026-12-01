import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { api } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { histogramOption, ridgeOption } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { Button, Select } from "../ui/primitives";
import { HowToRead, Notice, Slider, queryStatus } from "./common";

export function HistogramsPanel({ runId }: { runId: string }) {
  const { dark } = useTheme();
  const [kind, setKind] = useState<string | undefined>(undefined);
  const [group, setGroup] = useState<string | undefined>(undefined);
  const [epochIdx, setEpochIdx] = useState<number | null>(null);
  const q = useQuery({
    queryKey: ["histograms", runId, kind, group],
    queryFn: () => api.histograms(runId, kind, group),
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
          <div role="group" aria-label="Histogram of" className="flex gap-2">
            {q.data.kinds.map((k) => (
              <Button key={k} active={k === set.kind} onClick={() => setKind(k)}>
                {k === "weights" ? "Weights" : "Gradients"}
              </Button>
            ))}
          </div>
        )}
        <label className="flex flex-col gap-1 text-sm">
          <span className="text-muted-foreground">Layer group</span>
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
        <EChart option={bars} height={300} label={`${set.group} ${set.kind} at epoch ${epoch}`} />
        <EChart option={ridge} height={300} label={`${set.group} ${set.kind} epoch by epoch`} />
      </div>
      <HowToRead>{q.data.how_to_read}</HowToRead>
    </div>
  );
}
